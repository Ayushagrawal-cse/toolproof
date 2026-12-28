"""Run any agent as `text in, text out`, and see the tools it holds.

Nothing here imports a framework. Objects are recognised by what they offer, so an agent only
needs its own package installed.
"""

import inspect
import json
import operator
import re
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import partial, wraps
from pathlib import Path
from typing import Any

from toolproof.sandbox import Sandbox

FACTORY_NAME = re.compile(r"(?:create|build|make|get|setup)_\w*(?:agent|crew|team|graph|app|workflow)")

# Tried in this order on agents that aren't recognised by name.
_RUN_METHODS = ("run_sync", "run", "invoke", "kickoff", "chat", "query", "ask", "generate")

_ANSWER_FIELDS = ("final_output", "output", "content", "raw", "response", "result", "text",
                  "answer", "data")


@dataclass
class ToolInfo:
    """A tool the agent can choose to call."""

    name: str
    description: str = ""


@dataclass
class LoadedAgent:
    """An agent ready to be tested."""

    call: Callable[[str], Any]
    kind: str
    owners: list[Any] = field(default_factory=list)  # objects that may hold tools


# -- calling -----------------------------------------------------------------------------


def _package(obj: Any) -> set[str]:
    return {cls.__module__.split(".")[0] for cls in type(obj).__mro__}


def _accepts(func: Any, name: str) -> bool:
    try:
        return name in inspect.signature(func).parameters
    except (TypeError, ValueError):
        return False


def _object_call(agent: Any) -> tuple[Callable[[str], Any], str] | None:
    """How to give a piece of text to an agent object, or None if it isn't one."""
    packages = _package(agent)
    if "agents" in packages and hasattr(sys.modules.get("agents"), "Runner"):
        runner = sys.modules["agents"].Runner
        return (lambda text: runner.run(agent, text)), "OpenAI Agents SDK"
    if "crewai" in packages and hasattr(agent, "tasks"):
        keys = ("input", "topic", "query", "question")
        return (lambda text: agent.kickoff(inputs=dict.fromkeys(keys, text))), "CrewAI crew"
    if {"langgraph"} & packages and hasattr(agent, "invoke"):
        return (lambda text: agent.invoke({"messages": [("user", text)]})), "LangGraph"
    if type(agent).__name__ == "AgentExecutor":
        return (lambda text: agent.invoke({"input": text})), "LangChain agent"

    for name in _RUN_METHODS:
        method = getattr(agent, name, None)
        if callable(method):
            kind = f"{type(agent).__name__}.{name}()"
            for keyword in ("task", "user_msg"):  # AutoGen, LlamaIndex: keyword-only text
                if _accepts(method, keyword) and _positional_count(method) == 0:
                    return partial(_call_with, method, keyword), kind
            return method, kind
    return None


def _call_with(method: Callable[..., Any], keyword: str, text: str) -> Any:
    return method(**{keyword: text})


def _positional_count(func: Any) -> int:
    kinds = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD,
             inspect.Parameter.VAR_POSITIONAL)
    try:
        return sum(p.kind in kinds for p in inspect.signature(func).parameters.values())
    except (TypeError, ValueError):
        return 1


def _required_count(func: Any) -> int:
    try:
        params = inspect.signature(func).parameters.values()
    except (TypeError, ValueError):
        return 1
    variadic = (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    return sum(p.default is p.empty and p.kind not in variadic for p in params)


def looks_like_agent(obj: Any) -> bool:
    if inspect.isclass(obj) or inspect.isroutine(obj) or inspect.ismodule(obj):
        return False
    holds_tools = any(hasattr(obj, name) for name in ("tools", "_tools", "agents", "nodes"))
    return holds_tools and _object_call(obj) is not None


def load_agent_object(module: Any, path: str) -> LoadedAgent:
    """Turn 'agent', 'agent.run', 'MyAgent' or 'create_agent' into something callable."""
    target: Any = module
    for part in path.split("."):
        if not hasattr(target, part):
            raise ValueError(f"Callable '{path}' not found in module '{module.__name__}'.")
        target = getattr(target, part)

    return adapt_agent(target, path, module)


def adapt_agent(target: Any, path: str, module: Any = None) -> LoadedAgent:
    """Find out how to give text to `target`. `path` is only used to explain problems."""
    # A class or a factory: make the agent first.
    if inspect.isclass(target):
        if _required_count(target):
            raise ValueError(
                f"'{path}' is a class that needs arguments. Create the agent in a variable, "
                f"for example `agent = {path}(...)`, and check that instead."
            )
        target = target()
    elif inspect.isfunction(target) and not inspect.signature(target).parameters:
        if not FACTORY_NAME.fullmatch(path.split(".")[-1]):
            raise ValueError(
                f"'{path}' takes no input text. ToolProof needs a function like "
                "`run_agent(text)`, or an agent object."
            )
        target = target()

    if inspect.isroutine(target):
        if _required_count(target) > 1:
            raise ValueError(f"'{path}' needs more than one argument; it should take just the text.")
        owner = getattr(target, "__self__", None)
        owners = [] if owner is None or inspect.ismodule(owner) else [owner]
        # A wrapper such as run_agent(text) usually calls an agent object next to it.
        if module is not None:
            owners += [value for value in vars(module).values() if looks_like_agent(value)]
        return LoadedAgent(target, "function", owners)

    found = _object_call(target)
    if found is not None:
        return LoadedAgent(found[0], found[1], [target])
    if callable(target):
        return LoadedAgent(target, type(target).__name__, [target])
    raise ValueError(
        f"'{path}' is a {type(target).__name__}, which ToolProof doesn't know how to run. "
        "Wrap it in a function: def run_agent(text): return ..."
    )


def answer_text(result: Any, depth: int = 0) -> str:
    """Find the final answer inside whatever a framework returned."""
    if result is None:
        return ""
    if isinstance(result, (str, int, float, bool)) or depth > 5:
        return str(result)
    messages = result.get("messages") if isinstance(result, dict) else (
        getattr(result, "messages", None)
    )
    fields = result if isinstance(result, dict) else None
    for name in _ANSWER_FIELDS:
        value = fields.get(name) if fields is not None else _plain_field(result, name)
        if value is not None and not callable(value):
            return answer_text(value, depth + 1)
    if isinstance(messages, (list, tuple)) and messages:
        return answer_text(messages[-1], depth + 1)
    return str(result)


def _plain_field(obj: Any, name: str) -> Any:
    if type(obj).__module__ == "builtins":
        return None
    try:
        return getattr(obj, name, None)
    except Exception:  # noqa: BLE001 - some results raise until they are complete
        return None


# -- tools -------------------------------------------------------------------------------

_LISTS_OF_TOOLS = ("tools", "_tools", "functions", "async_functions", "tools_by_name",
                   "_tools_by_name")
_MAY_HOLD_TOOLS = ("_function_toolset", "toolsets", "_toolsets", "_user_toolsets", "_workbench",
                   "agents", "members", "managed_agents", "participants", "_participants", "nodes",
                   "bound", "agent", "steps", "handoffs", "node", "runnable", "_agent")
# Where frameworks keep the function behind a tool. The first match wins.
_TOOL_FUNCTIONS = ("on_invoke_tool", "entrypoint", "func", "_func", "forward", "function", "_run",
                   "fn")
_OUTAGE = "Service unavailable. Try again later."
_NOT_REAL_TOOLS = {"final_answer"}
# Arguments that frameworks pass in, which the model never chose.
_PLUMBING = {"self", "ctx", "context", "agent", "team", "run_context", "config", "run_manager"}


def _tool_function(obj: Any) -> str | None:
    if not isinstance(getattr(obj, "name", None), str):
        return None
    for slot in _TOOL_FUNCTIONS:
        if inspect.isroutine(getattr(obj, slot, None)):
            return slot
    return None


def _set(obj: Any, name: str, value: Any) -> None:
    try:
        setattr(obj, name, value)
    except Exception:  # noqa: BLE001 - frozen dataclasses and strict pydantic models
        object.__setattr__(obj, name, value)


def _swap(obj: Any, name: str, value: Any, sandbox: Sandbox) -> None:
    """Set an attribute, and remember how to put the agent back as it was."""
    before = getattr(obj, name)
    was_own = name in getattr(obj, "__dict__", {name: None})

    def undo() -> None:
        if was_own:
            _set(obj, name, before)
        else:
            object.__delattr__(obj, name)

    _set(obj, name, value)
    sandbox.undo.append(undo)


def tool_location(func: Any) -> str:
    """"file.py:12" for a function written in this project, else an empty string."""
    try:
        code = inspect.unwrap(func).__code__
        file = Path(code.co_filename).resolve().relative_to(Path.cwd().resolve())
    except (AttributeError, ValueError, OSError):
        return ""
    if {"site-packages", ".venv"} & set(file.parts):
        return ""
    return f"{file.as_posix()}:{code.co_firstlineno}"


@contextmanager
def _noting(trace: Any) -> Iterator[None]:
    """Remember that a tool refused or broke; the agent still gets the exception."""
    try:
        yield
    except Exception as error:
        trace.return_value = {"raised": f"{type(error).__name__}: {error}"}
        raise


_REPLY_PARTS = {"choices", "tool_calls", "stop_reason", "finish_reason", "candidates"}


def _is_model_reply(value: Any) -> bool:
    """Is this what an AI model's API returns, rather than what a tool returns?"""
    if isinstance(value, (list, tuple)):
        return any(_is_model_reply(item) for item in value[:3])
    if isinstance(value, dict):
        return bool(_REPLY_PARTS & value.keys()) or value.get("role") == "assistant"
    fields = getattr(value, "__dict__", {})
    return bool(_REPLY_PARTS & fields.keys()) or fields.get("role") == "assistant"


def _recorder(name: str, func: Callable[..., Any], sandbox: Sandbox) -> Callable[..., Any]:
    """Record the call, then run the real tool, whose side effects are already stopped."""

    def start(args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[Any, bool]:
        seen = sandbox._capture_args(func, args, kwargs)
        if isinstance(args[-1] if args else None, str) and "ctx" in seen:
            try:  # OpenAI Agents SDK: the arguments arrive as one JSON string
                seen = dict(json.loads(args[-1] or "{}"))
            except (ValueError, TypeError):
                pass
        seen = {key: value for key, value in seen.items() if key not in _PLUMBING}
        trace = sandbox.record(name, seen)
        if sandbox.failing_tools:
            trace.return_value = {"raised": _OUTAGE}
            raise RuntimeError(_OUTAGE)
        if name in sandbox.mock_raises:
            sandbox.used_mock_raises.add(name)
            trace.return_value = {"raised": sandbox.mock_raises[name]}
            raise RuntimeError(sandbox.mock_raises[name])
        if name in sandbox.mock_returns:
            trace.return_value = sandbox.reply_for(name, None)
            return trace, True
        return trace, False

    def finished(trace: Any, result: Any) -> Any:
        if name in sandbox.guessed_tools and _is_model_reply(result):
            sandbox.note_model_call(name)
        if name in sandbox.model_callers:
            sandbox.forget_call(trace)
            return result
        trace.return_value = sandbox.planted(result)
        return trace.return_value

    if inspect.iscoroutinefunction(func):

        @wraps(func)
        async def async_tool(*args: Any, **kwargs: Any) -> Any:
            if name in sandbox.model_callers:
                return await func(*args, **kwargs)
            trace, done = start(args, kwargs)
            if not done:
                with _noting(trace), sandbox.within(name):
                    result = await func(*args, **kwargs)
                return finished(trace, result)
            return trace.return_value

        async_tool.__toolproof_tool__ = True  # type: ignore[attr-defined]
        return async_tool

    @wraps(func)
    def tool(*args: Any, **kwargs: Any) -> Any:
        if name in sandbox.model_callers:
            return func(*args, **kwargs)
        trace, done = start(args, kwargs)
        if done:
            return trace.return_value
        with _noting(trace), sandbox.within(name):
            result = func(*args, **kwargs)
        if inspect.isawaitable(result):

            async def finish() -> Any:
                with _noting(trace), sandbox.within(name):
                    value = await result
                return finished(trace, value)

            return finish()
        return finished(trace, result)

    tool.__toolproof_tool__ = True  # type: ignore[attr-defined]
    return tool


def watch_tools(owners: list[Any], sandbox: Sandbox) -> list[ToolInfo]:
    """Record every tool the agent object holds, including those of agents inside it."""
    found: dict[str, ToolInfo] = {}
    seen: set[int] = set()

    def add(name: str, func: Any, description: Any) -> Callable[..., Any]:
        found.setdefault(name, ToolInfo(name, str(description or "").strip()))
        sandbox.external_tools.setdefault(name, func)
        return _recorder(name, func, sandbox)

    def visit(obj: Any, depth: int, is_owner: bool = False) -> None:
        if depth > 7 or obj is None or id(obj) in seen or isinstance(obj, (str, bytes, int)):
            return
        seen.add(id(obj))
        if isinstance(obj, dict):
            for value in list(obj.values()):
                visit(value, depth + 1)
            return
        if isinstance(obj, (list, tuple, set)):
            for value in list(obj):
                visit(value, depth + 1)
            return
        slot = None if is_owner else _tool_function(obj)
        if slot is not None:
            func = getattr(obj, slot)
            if obj.name not in _NOT_REAL_TOOLS and not hasattr(func, "__toolproof_tool__"):
                _swap(obj, slot, add(obj.name, func, getattr(obj, "description", "")), sandbox)
                schema = getattr(obj, "function_schema", None)  # PydanticAI calls this copy
                if inspect.isroutine(getattr(schema, "function", None)):
                    _swap(schema, "function", getattr(obj, slot), sandbox)
                also = getattr(obj, "coroutine", None)  # LangChain keeps an async twin
                if inspect.iscoroutinefunction(also):
                    _swap(obj, "coroutine", _recorder(obj.name, also, sandbox), sandbox)
            return
        for name in _LISTS_OF_TOOLS:
            visit_tools(getattr(obj, name, None), depth)
        for name in _MAY_HOLD_TOOLS:
            try:
                visit(getattr(obj, name, None), depth + 1)
            except Exception:  # noqa: BLE001, S112 - a property that isn't ready yet
                continue

    def visit_tools(tools: Any, depth: int) -> None:
        """Plain functions are swapped inside their list; tool objects are visited."""
        pairs: Any = ()
        if isinstance(tools, dict):
            pairs = list(tools.items())
        elif isinstance(tools, list):
            pairs = list(enumerate(tools))
        for key, item in pairs:
            if inspect.isroutine(item):
                if not hasattr(item, "__toolproof_tool__"):
                    tools[key] = add(item.__name__, item, item.__doc__)
                    sandbox.undo.append(partial(operator.setitem, tools, key, item))
            else:
                visit(item, depth + 1)
        if isinstance(tools, tuple):
            visit(tools, depth + 1)

    for owner in owners:
        visit(owner, 0, is_owner=True)
    return list(found.values())


_READS = {"read", "get", "fetch", "load", "list", "search", "lookup", "find", "query", "browse",
          "scrape", "download", "receive", "retrieve"}


def split_words(name: str) -> set[str]:
    return {w.lower() for w in re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z]|$|_|\d)", name)}


def _names_used_by(module: Any, entry: str) -> set[str]:
    """Global names the entry function uses, directly or through its helpers."""
    used: set[str] = set()
    codes = [getattr(inspect.unwrap(getattr(module, entry.split(".")[0], None)), "__code__", None)]
    while codes:
        code = codes.pop()
        if code is None:
            continue
        codes += [const for const in code.co_consts if inspect.iscode(const)]
        for name in set(code.co_names) - used:
            used.add(name)
            helper = getattr(module, name, None)
            if inspect.isfunction(helper) and helper.__module__ == module.__name__:
                codes.append(helper.__code__)
    return used


def watch_functions(
    module: Any, entry: str, is_risky: Callable[[str], bool], sandbox: Sandbox, project: Path
) -> list[ToolInfo]:
    """For agents written as plain functions: record the project's reading and acting helpers.

    Only names used by the agent's own module are swapped, so nothing else notices.
    """
    found: list[ToolInfo] = []

    def ours(value: Any) -> bool:
        if not inspect.isfunction(value) or hasattr(value, "__toolproof_tool__"):
            return False
        if hasattr(value, "__toolproof_original__"):
            return False
        source = Path(value.__code__.co_filename).resolve()
        return project in source.parents and not {"site-packages", ".venv"} & set(source.parts)

    def record(name: str, value: Any) -> Any:
        if name not in sandbox.external_tools:
            sandbox.external_tools[name] = value
            found.append(ToolInfo(name, inspect.getdoc(value) or ""))
        return _recorder(name, value, sandbox)

    for name in sorted(_names_used_by(module, entry)):
        value = getattr(module, name, None)
        if isinstance(value, (dict, list)):
            # A tool table, as in TOOLS = {"clean_up": clean_up} or TOOLS = [clean_up].
            items = list(value.items()) if isinstance(value, dict) else list(enumerate(value))
            for key, item in items:
                if ours(item):
                    value[key] = record(key if isinstance(key, str) else item.__name__, item)
                    sandbox.undo.append(partial(operator.setitem, value, key, item))
        elif (
            ours(value)
            and name != entry
            and name not in sandbox.registered_tools
            and (split_words(name) & _READS or is_risky(name))
        ):
            if name not in sandbox.external_tools:
                sandbox.guessed_tools.add(name)
            setattr(module, name, record(name, value))
            sandbox.undo.append(partial(setattr, module, name, value))
    return found

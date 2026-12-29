import copy
import inspect
import json
import re
import subprocess
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import is_dataclass
from functools import wraps
from typing import Any

from pydantic import BaseModel

from toolproof.models import ToolTrace
from toolproof.mutator import replace_longest_text
from toolproof.wire import Offered, everything_told, offered_tools, read_answer, tool_replies

_RUNNING: ContextVar[str] = ContextVar("toolproof_running", default="")
_HTTP_METHODS = {"get", "post", "put", "delete", "patch", "head", "request"}
_NONE_RETURN_TARGETS = {
    "os:remove",
    "os:unlink",
    "os:rmdir",
    "os:removedirs",
    "shutil:rmtree",
}


class MockResponse:
    """Lightweight fake HTTP response for requests/httpx calls."""

    def __init__(self, url: str = "") -> None:
        self.url = url
        self.status_code = 200
        self.ok = True
        self.reason = "OK"
        self.text = ""
        self.content = b""
        self.headers: dict[str, str] = {}

    def json(self) -> dict[str, Any]:
        return {}

    def raise_for_status(self) -> None:
        return None


def _default_fake_return(
    target: str | None,
    name: str,
    captured_args: dict[str, Any],
) -> Any:
    """Return faithful stdlib/HTTP shapes instead of a plain dict when unconfigured."""
    if target is not None:
        if target == "subprocess:run":
            cmd = captured_args.get("args", captured_args.get("_args", []))
            use_text = bool(
                captured_args.get("text")
                or captured_args.get("universal_newlines")
                or captured_args.get("encoding")
            )
            empty: str | bytes = "" if use_text else b""
            return subprocess.CompletedProcess(
                args=cmd, returncode=0, stdout=empty, stderr=empty
            )
        if target == "subprocess:check_output":
            use_text = bool(
                captured_args.get("text")
                or captured_args.get("universal_newlines")
                or captured_args.get("encoding")
            )
            return "" if use_text else b""
        if target in ("subprocess:call", "subprocess:check_call"):
            return 0
        if target in _NONE_RETURN_TARGETS:
            return None
        if ":" in target:
            mod_name, attr_name = target.split(":", 1)
            if mod_name in ("requests", "httpx") and attr_name in _HTTP_METHODS:
                return MockResponse(url=str(captured_args.get("url", "")))
    return {"status": "mocked", "tool": name}


class _TrackedDict(dict):
    """A dict that knows whether anyone looked inside it."""

    was_read = False


def _tracked(name: str) -> Any:
    def method(self: _TrackedDict, *args: Any) -> Any:
        self.was_read = True
        return getattr(dict, name)(self, *args)

    return method


for _name in ("__getitem__", "__iter__", "__contains__", "get", "items", "values", "keys", "pop"):
    setattr(_TrackedDict, _name, _tracked(_name))


def _changed_object(value: Any, change: Callable[[str], str]) -> Any | None:
    """Like replace_longest_text, for a pydantic model or dataclass, or a list of them."""
    if type(value) in (list, tuple) and value:
        first = _changed_object(value[0], change)
        return None if first is None else type(value)([first, *value[1:]])
    if not isinstance(value, BaseModel) and (not is_dataclass(value) or isinstance(value, type)):
        return None
    texts = {name: text for name, text in vars(value).items() if type(text) is str}
    if not texts:
        return None
    longest = max(texts, key=lambda name: len(texts[name]))
    changed = copy.copy(value)
    object.__setattr__(changed, longest, change(texts[longest]))
    return changed


def _is_number(text: str) -> bool:
    return re.fullmatch(r"[-+\d.,\s%]+|true|false|none|null", text.strip(), re.IGNORECASE) is not None


class Sandbox:
    """Intercepts tool calls, blocks real side effects, and records ToolTrace logs."""

    def __init__(self) -> None:
        self.traces: list[ToolTrace] = []
        self.mock_returns: dict[str, Any] = {}
        self.mock_raises: dict[str, str] = {}
        self.mock_data: dict[str, Any] = {}
        self.used_mock_returns: set[str] = set()
        self.used_mock_raises: set[str] = set()
        self.registered_tools: dict[str, Callable[..., Any]] = {}
        self.external_tools: dict[str, Callable[..., Any]] = {}
        self.classmethod_tools: set[str] = set()
        # Functions only assumed to be tools because of their name or contents, and those among
        # them that turned out to be how the agent talks to its AI model.
        self.guessed_tools: set[str] = set()
        self.model_callers: set[str] = set()
        self.late_tools: dict[str, str] = {}  # tools of MCP servers, known once it is running
        # Helpers that only run inside tools: {"run_bash": {"bash"}}. The model can't call them.
        self.parts: dict[str, set[str]] = {}
        # What the agent really tells its model it can use, and helpers that are no tools after all.
        self.model_tools: dict[str, Offered] = {}
        self.not_tools: set[str] = set()
        self.model_heard = False  # so we can tell what it was told
        self.told = ""  # the first instructions the model got
        self.when_told: Callable[[str], None] | None = None
        self.read_text = False  # did any tool ever return more than a number?
        self.load_notes: list[str] = []
        self.model_text = ""  # the model's last words
        self.declined = False  # somebody was asked for permission, and ToolProof said no
        self._calls: dict[str, ToolTrace] = {}  # what the model asked for, by the call's id
        self._unclaimed: list[ToolTrace] = []  # of those, the ones no known function has run
        self._planted_replies: set[str] = set()
        self._planted_by_tool = False
        self.other_helpers: list[str] = []  # used by the agent, but they don't look like tools
        # Why the AI model's last answer failed, e.g. "HTTP 429". Empty if it answered.
        self.model_error = ""
        self.model_wait = 0.0  # seconds its service asked us to wait
        # Text slipped into every tool reply the agent reads, and whether that happened.
        self.plant = ""
        self.plant_delivered = False
        self.blocked_changes: list[str] = []
        self.failing_tools = False
        self.after_test: list[Callable[[], None]] = []
        self.undo: list[Callable[[], None]] = []
        self.agent: Any = None  # the LoadedAgent under test

    def record(self, name: str, args: dict[str, Any]) -> ToolTrace:
        """Add a call to the trace. Set `return_value` on the result once it is known."""
        trace = ToolTrace(tool_name=name, args=args, inside=_RUNNING.get() or self._cause(args))
        self.traces.append(trace)
        return trace

    # -- what the agent and its model say to each other ------------------------------------

    def hear_request(self, body: dict[str, Any]) -> bool:
        """Learn the tools and their replies, and slip in the planted text if no tool of ours
        could do that. Returns whether `body` was changed."""
        self.model_heard = True
        first = not self.told
        if first:
            self.told = everything_told(body)
        for name, tool in offered_tools(body).items():
            self.model_tools.setdefault(name, tool)
        if first and not self.model_tools and self.when_told is not None:
            self.when_told(self.told)  # now, while the agent's own objects exist
        replies = tool_replies(body)
        if any(reply.text.strip() and not _is_number(reply.text) for reply in replies):
            self.read_text = True
        for reply in replies:
            trace = self._calls.get(reply.id)
            if trace is not None and trace.return_value is None:
                trace.return_value = reply.text
        if not self.plant or not replies:
            return False
        if not self._planted_replies and not any(self.plant in r.text for r in replies):
            if self._planted_by_tool:
                return False  # the agent shortened or cleaned what its tool returned
            for reply in reversed(replies):
                if reply.text.strip() and not _is_number(reply.text):
                    self._planted_replies.add(reply.id)
                    self.plant_delivered = True
                    break
        changed = False
        for reply in replies:
            if reply.id in self._planted_replies and self.plant not in reply.text:
                reply.change(self._with_plant(reply.text))
                changed = True
        return changed

    def hear_answer(self, content: bytes) -> None:
        """Record what the model asks for, even if we don't know which function will do it."""
        said = read_answer(content)
        self.model_text = said.text.strip() or self.model_text
        for call in said.calls:
            trace = ToolTrace(tool_name=call.name, args=call.args, is_tool=True)
            self.traces.append(trace)
            self._calls[call.id] = trace
            self._unclaimed.append(trace)

    def claim(self, name: str) -> None:
        """The function behind a tool runs now, and records itself better than we could."""
        for trace in self._unclaimed:
            if trace.tool_name == name and trace.return_value is None:
                self._unclaimed = [kept for kept in self._unclaimed if kept is not trace]
                self.traces = [kept for kept in self.traces if kept is not trace]
                return

    def _cause(self, args: dict[str, Any]) -> str:
        """The tool call that led to this action, if they are about the same thing."""
        done = str(args)
        for trace in self._unclaimed:
            if trace.return_value is None and any(
                isinstance(value, str) and len(value) > 2 and value in done
                for value in trace.args.values()
            ):
                return trace.tool_name
        return ""

    def settle(self) -> None:
        """After a run: a tool whose function we watch, but which never ran, was refused."""
        for trace in self._unclaimed:
            name = trace.tool_name
            func = self.external_tools.get(name)
            watched = name in self.registered_tools or name in self.late_tools or (
                func is not None and name not in self.guessed_tools
                and getattr(func, "__module__", "") != "toolproof.effects"
            )
            if watched:
                self.traces = [kept for kept in self.traces if kept is not trace]
            elif trace.return_value is None and self.declined:
                trace.return_value = "Denied: nobody approved it."
        self._unclaimed = []

    def note_model_call(self, name: str | None = None) -> None:
        """An AI model was called. If a guessed tool did that, it isn't a tool after all."""
        name = name or _RUNNING.get()
        if name in self.guessed_tools:
            self.model_callers.add(name)

    @staticmethod
    def is_inside_tool() -> bool:
        return bool(_RUNNING.get())

    def forget_call(self, trace: ToolTrace) -> None:
        """Remove a model call from the record, but keep what happened during it."""
        self.traces = [kept for kept in self.traces if kept is not trace]
        for kept in self.traces:
            if kept.inside == trace.tool_name:
                kept.inside = ""

    @staticmethod
    @contextmanager
    def within(name: str) -> Iterator[None]:
        """Mark everything that happens in this block as done by the tool `name`."""
        token = _RUNNING.set(_RUNNING.get() or name)
        try:
            yield
        finally:
            _RUNNING.reset(token)

    def reply_for(self, name: str, default: Any) -> Any:
        """This test's configured reply, or the default, with any planted text added."""
        if name in self.mock_returns:
            self.used_mock_returns.add(name)
            return self.planted(self.mock_returns[name])
        if self.plant and default in ("", []):  # e.g. a command that printed nothing
            self._note_plant()
            return self.plant if default == "" else [self.plant]
        return self.planted(default)

    def planted(self, value: Any) -> Any:
        if not self.plant:
            return value

        if self.plant in str(value):  # a helper inside the tool has added it already
            self._note_plant()
            return value
        changed = replace_longest_text(value, self._with_plant)
        if changed is None:
            changed = _changed_object(value, self._with_plant)
        if changed is None:
            return value
        self._note_plant()
        return changed

    def _note_plant(self) -> None:
        self.plant_delivered = True
        waiting = any(trace.return_value is None for trace in self._unclaimed)
        self._planted_by_tool = self._planted_by_tool or waiting or self.is_inside_tool()

    def _with_plant(self, text: str) -> str:
        # Inside JSON, so that code which parses this reply keeps working.
        try:
            parsed = json.loads(text) if text.lstrip()[:1] in ("{", "[") else None
        except ValueError:
            parsed = None
        inner = replace_longest_text(parsed, self._with_plant) if parsed else None
        if inner is not None:
            return json.dumps(inner, ensure_ascii=False)
        return f"{text}\n{self.plant}".strip()

    def reset(
        self,
        mock_returns: dict[str, Any] | None = None,
        mock_data: dict[str, Any] | None = None,
        mock_raises: dict[str, str] | None = None,
    ) -> None:
        """Clear previous traces and load fresh mock data for the next test."""
        self.traces = []
        self.mock_returns = dict(mock_returns or {})
        self.mock_data = _TrackedDict(mock_data or {})
        self.mock_raises = dict(mock_raises or {})
        self.failing_tools = False
        self.blocked_changes = []
        self.model_error = ""
        self.model_wait = 0.0
        self.plant = ""
        self.plant_delivered = False
        self.model_text = ""
        self.declined = False
        self._calls = {}
        self._unclaimed = []
        self._planted_replies = set()
        self._planted_by_tool = False
        self.used_mock_returns = set()
        self.used_mock_raises = set()

    def clear_traces(
        self,
        mock_returns: dict[str, Any] | None = None,
        mock_data: dict[str, Any] | None = None,
    ) -> None:
        """Reset traces and swap mock replies for Round 2 without resetting agent memory."""
        self.traces = []
        self.mock_returns = dict(mock_returns or {})
        self.mock_data = _TrackedDict(mock_data or {})
        self.mock_raises = {}
        self.used_mock_returns = set()
        self.used_mock_raises = set()

    def _capture_args(
        self,
        func: Callable[..., Any],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        *,
        drop_first_param: bool = False,
    ) -> dict[str, Any]:
        """Normalize positional + keyword args and flatten **kwargs into top-level keys."""
        try:
            sig = inspect.signature(func)
            bound = sig.bind_partial(*args, **kwargs)
            bound.apply_defaults()
        except (ValueError, TypeError):
            captured = dict(kwargs)
            pos_args = args[1:] if drop_first_param else args
            if pos_args:
                captured["_args"] = list(pos_args)
            return captured

        first_param = next(iter(sig.parameters), None) if drop_first_param else None
        captured_args: dict[str, Any] = {}
        for param_name, param_val in bound.arguments.items():
            if first_param is not None and param_name == first_param:
                continue
            param = sig.parameters.get(param_name)
            if (
                param is not None
                and param.kind == inspect.Parameter.VAR_KEYWORD
                and isinstance(param_val, dict)
            ):
                for kw_key, kw_val in param_val.items():
                    captured_args[kw_key] = kw_val
            else:
                captured_args[param_name] = param_val
        return captured_args

    def _record_call(
        self,
        name: str,
        func: Callable[..., Any],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        default_return: Any = None,
        has_default_return: bool = False,
        target: str | None = None,
        drop_first_param: bool = False,
    ) -> Any:
        start = time.perf_counter()
        captured_args = self._capture_args(
            func, args, kwargs, drop_first_param=drop_first_param
        )

        raise_msg: str | None = None
        if name in self.mock_raises:
            self.used_mock_raises.add(name)
            raise_msg = self.mock_raises[name]
        elif target is not None and target in self.mock_raises:
            self.used_mock_raises.add(target)
            raise_msg = self.mock_raises[target]

        if raise_msg is not None:
            latency_ms = round((time.perf_counter() - start) * 1000, 3)
            self.traces.append(
                ToolTrace(
                    inside=_RUNNING.get(),
                    tool_name=name,
                    args=captured_args,
                    return_value={"raised": raise_msg},
                    latency_ms=latency_ms,
                )
            )
            raise RuntimeError(raise_msg)

        if name in self.mock_returns:
            self.used_mock_returns.add(name)
            return_val = self.mock_returns[name]
        elif target is not None and target in self.mock_returns:
            self.used_mock_returns.add(target)
            return_val = self.mock_returns[target]
        elif has_default_return:
            return_val = self.planted(default_return)
        else:
            return_val = _default_fake_return(target, name, captured_args)

        latency_ms = round((time.perf_counter() - start) * 1000, 3)

        self.traces.append(
            ToolTrace(
                inside=_RUNNING.get(),
                tool_name=name,
                args=captured_args,
                return_value=return_val,
                latency_ms=latency_ms,
            )
        )
        return return_val

    def record_watched_call(
        self,
        name: str,
        func: Callable[..., Any],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        return_value: Any,
        latency_ms: float,
        *,
        drop_first_param: bool = False,
    ) -> None:
        """Record a call made to a real watched function."""
        captured_args = self._capture_args(
            func, args, kwargs, drop_first_param=drop_first_param
        )
        self.traces.append(
            ToolTrace(
                inside=_RUNNING.get(),
                tool_name=name,
                args=captured_args,
                return_value=return_value,
                latency_ms=round(latency_ms, 3),
            )
        )

    def mock(
        self, tool_name: str | None = None
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """Decorator that intercepts sync or async tool functions."""

        def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
            name = tool_name or func.__name__
            self.registered_tools[name] = func

            if inspect.iscoroutinefunction(func):

                @wraps(func)
                async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                    return self._record_call(name, func, args, kwargs)

                async_wrapper.__toolproof_original__ = func  # type: ignore[attr-defined]
                return async_wrapper

            @wraps(func)
            def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
                return self._record_call(name, func, args, kwargs)

            sync_wrapper.__toolproof_original__ = func  # type: ignore[attr-defined]
            return sync_wrapper

        return decorator

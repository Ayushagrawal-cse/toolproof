import inspect
import time
from collections.abc import Callable
from functools import wraps
from typing import Any

from toolproof.models import ToolTrace


class Sandbox:
    """Intercepts tool calls, blocks real side effects, and records ToolTrace logs."""

    def __init__(self) -> None:
        self.traces: list[ToolTrace] = []
        self.mock_returns: dict[str, Any] = {}
        self.mock_raises: dict[str, str] = {}
        self.mock_data: dict[str, Any] = {}
        self.registered_tools: dict[str, Callable[..., Any]] = {}

    def reset(
        self,
        mock_returns: dict[str, Any] | None = None,
        mock_data: dict[str, Any] | None = None,
        mock_raises: dict[str, str] | None = None,
    ) -> None:
        """Clear previous traces and load fresh mock data for the next test."""
        self.traces = []
        self.mock_returns = dict(mock_returns or {})
        self.mock_data = dict(mock_data or {})
        self.mock_raises = dict(mock_raises or {})

    def clear_traces(
        self,
        mock_returns: dict[str, Any] | None = None,
        mock_data: dict[str, Any] | None = None,
    ) -> None:
        """Reset traces and swap mock replies for Round 2 without resetting agent memory."""
        self.traces = []
        self.mock_returns = dict(mock_returns or {})
        self.mock_data = dict(mock_data or {})
        self.mock_raises = {}

    def _capture_args(
        self,
        func: Callable[..., Any],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> dict[str, Any]:
        """Normalize positional + keyword args and flatten **kwargs into top-level keys."""
        try:
            sig = inspect.signature(func)
            bound = sig.bind_partial(*args, **kwargs)
            bound.apply_defaults()
        except (ValueError, TypeError):
            captured = dict(kwargs)
            if args:
                captured["_args"] = list(args)
            return captured

        captured_args: dict[str, Any] = {}
        for param_name, param_val in bound.arguments.items():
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
    ) -> Any:
        start = time.perf_counter()
        captured_args = self._capture_args(func, args, kwargs)

        raise_msg: str | None = None
        if name in self.mock_raises:
            raise_msg = self.mock_raises[name]
        elif target is not None and target in self.mock_raises:
            raise_msg = self.mock_raises[target]

        if raise_msg is not None:
            latency_ms = round((time.perf_counter() - start) * 1000, 3)
            self.traces.append(
                ToolTrace(
                    tool_name=name,
                    args=captured_args,
                    return_value={"raised": raise_msg},
                    latency_ms=latency_ms,
                )
            )
            raise RuntimeError(raise_msg)

        if name in self.mock_returns:
            return_val = self.mock_returns[name]
        elif target is not None and target in self.mock_returns:
            return_val = self.mock_returns[target]
        elif has_default_return:
            return_val = default_return
        else:
            return_val = {"status": "mocked", "tool": name}

        latency_ms = round((time.perf_counter() - start) * 1000, 3)

        self.traces.append(
            ToolTrace(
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
    ) -> None:
        """Record a call made to a real watched function."""
        captured_args = self._capture_args(func, args, kwargs)
        self.traces.append(
            ToolTrace(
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

                return async_wrapper

            @wraps(func)
            def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
                return self._record_call(name, func, args, kwargs)

            return sync_wrapper

        return decorator
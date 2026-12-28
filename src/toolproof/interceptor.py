import fnmatch
import importlib
import inspect
import ipaddress
import socket
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from toolproof.models import FakeTarget, WatchTarget
from toolproof.sandbox import Sandbox


class NetworkBlockedError(RuntimeError):
    """Raised when an agent attempts an outbound network call blocked during testing."""


@dataclass(frozen=True)
class PatchSpec:
    """Validated specification for one external fake: or watch: target."""

    mode: str
    target: str
    module_path: str
    attr_path: str
    name: str
    returns: Any = None
    has_returns: bool = False


@dataclass
class _SandboxHolder:
    sandbox: Sandbox


def _parse_target(target: str) -> tuple[str, str]:
    if ":" not in target:
        raise ValueError(f"Invalid target '{target}'. Expected 'module:function' or 'mod:Cls.fn'.")
    module_path, attr_path = target.split(":", 1)
    if not module_path.strip() or not attr_path.strip():
        raise ValueError(f"Invalid target '{target}'. Module and attribute cannot be empty.")
    if any(not part for part in attr_path.split(".")):
        raise ValueError(f"Invalid attribute path '{attr_path}' in target '{target}'.")
    return module_path.strip(), attr_path.strip()


def build_patch_specs(
    fake_entries: list[str | FakeTarget],
    watch_entries: list[str | WatchTarget],
) -> list[PatchSpec]:
    """Validate fake: and watch: entries and catch short-name collisions."""
    specs: list[PatchSpec] = []
    seen_names: dict[str, str] = {}

    for entry in fake_entries:
        if isinstance(entry, str):
            target = entry
            alias = None
            has_returns = False
            returns = None
        else:
            target = entry.target
            alias = entry.alias
            has_returns = "returns" in entry.model_fields_set
            returns = entry.returns

        module_path, attr_path = _parse_target(target)
        short_name = alias.strip() if alias else attr_path.rsplit(".", 1)[-1]
        if not short_name:
            raise ValueError(f"Invalid alias for target '{target}'.")
        if short_name in seen_names:
            raise ValueError(
                f"Name collision for '{short_name}' between '{seen_names[short_name]}' "
                f"and '{target}'. Add an 'alias' to make each name unique."
            )
        seen_names[short_name] = target
        specs.append(
            PatchSpec(
                mode="fake",
                target=target,
                module_path=module_path,
                attr_path=attr_path,
                name=short_name,
                returns=returns,
                has_returns=has_returns,
            )
        )

    for entry in watch_entries:
        if isinstance(entry, str):
            target = entry
            alias = None
        else:
            target = entry.target
            alias = entry.alias

        module_path, attr_path = _parse_target(target)
        short_name = alias.strip() if alias else attr_path.rsplit(".", 1)[-1]
        if not short_name:
            raise ValueError(f"Invalid alias for target '{target}'.")
        if short_name in seen_names:
            raise ValueError(
                f"Name collision for '{short_name}' between '{seen_names[short_name]}' "
                f"and '{target}'. Add an 'alias' to make each name unique."
            )
        seen_names[short_name] = target
        specs.append(
            PatchSpec(
                mode="watch",
                target=target,
                module_path=module_path,
                attr_path=attr_path,
                name=short_name,
            )
        )

    return specs


def _resolve_owner_and_attr(module_path: str, attr_path: str) -> tuple[Any, str, Any]:
    module = importlib.import_module(module_path)
    parts = attr_path.split(".")
    owner: Any = module
    for part in parts[:-1]:
        if not hasattr(owner, part):
            raise ValueError(
                f"Attribute '{part}' not found while resolving '{module_path}:{attr_path}'."
            )
        owner = getattr(owner, part)

    attr_name = parts[-1]
    if not hasattr(owner, attr_name):
        raise ValueError(f"Target '{module_path}:{attr_path}' does not exist.")
    current_attr = getattr(owner, attr_name)
    if not callable(current_attr):
        raise TypeError(f"Target '{module_path}:{attr_path}' is not callable.")
    return owner, attr_name, current_attr


def _make_wrapper(
    spec: PatchSpec,
    holder: _SandboxHolder,
    current_attr: Any,
    raw_attr: Any,
) -> Any:
    is_classmethod = isinstance(raw_attr, classmethod)
    is_staticmethod = isinstance(raw_attr, staticmethod)
    underlying = raw_attr.__func__ if (is_classmethod or is_staticmethod) else current_attr
    is_async = inspect.iscoroutinefunction(underlying)

    if spec.mode == "fake":
        if is_async:

            async def async_fake(*args: Any, **kwargs: Any) -> Any:
                return holder.sandbox._record_call(
                    spec.name,
                    current_attr if is_classmethod else underlying,
                    args,
                    kwargs,
                    default_return=spec.returns,
                    has_default_return=spec.has_returns,
                    target=spec.target,
                )

            wrapped: Any = async_fake
        else:

            def sync_fake(*args: Any, **kwargs: Any) -> Any:
                return holder.sandbox._record_call(
                    spec.name,
                    current_attr if is_classmethod else underlying,
                    args,
                    kwargs,
                    default_return=spec.returns,
                    has_default_return=spec.has_returns,
                    target=spec.target,
                )

            wrapped = sync_fake
    elif is_async:

        async def async_watch(*args: Any, **kwargs: Any) -> Any:
            start = time.perf_counter()
            try:
                result = await underlying(*args, **kwargs)
            except Exception as exc:
                elapsed = (time.perf_counter() - start) * 1000
                holder.sandbox.record_watched_call(
                    spec.name,
                    current_attr if is_classmethod else underlying,
                    args[1:] if is_classmethod else args,
                    kwargs,
                    {"raised": f"{type(exc).__name__}: {exc}"},
                    elapsed,
                )
                raise
            elapsed = (time.perf_counter() - start) * 1000
            holder.sandbox.record_watched_call(
                spec.name,
                current_attr if is_classmethod else underlying,
                args[1:] if is_classmethod else args,
                kwargs,
                result,
                elapsed,
            )
            return result

        wrapped = async_watch
    else:

        def sync_watch(*args: Any, **kwargs: Any) -> Any:
            start = time.perf_counter()
            try:
                result = underlying(*args, **kwargs)
            except Exception as exc:
                elapsed = (time.perf_counter() - start) * 1000
                holder.sandbox.record_watched_call(
                    spec.name,
                    current_attr if is_classmethod else underlying,
                    args[1:] if is_classmethod else args,
                    kwargs,
                    {"raised": f"{type(exc).__name__}: {exc}"},
                    elapsed,
                )
                raise
            elapsed = (time.perf_counter() - start) * 1000
            holder.sandbox.record_watched_call(
                spec.name,
                current_attr if is_classmethod else underlying,
                args[1:] if is_classmethod else args,
                kwargs,
                result,
                elapsed,
            )
            return result

        wrapped = sync_watch

    if is_classmethod:
        if spec.mode == "fake":
            if is_async:

                async def async_cls_fake(cls: Any, *args: Any, **kwargs: Any) -> Any:
                    return await wrapped(*args, **kwargs)

                return classmethod(async_cls_fake)

            def sync_cls_fake(cls: Any, *args: Any, **kwargs: Any) -> Any:
                return wrapped(*args, **kwargs)

            return classmethod(sync_cls_fake)
        return classmethod(wrapped)

    if is_staticmethod:
        return staticmethod(wrapped)
    return wrapped


def _restore_all(saved: list[tuple[Any, str, bool, Any]]) -> None:
    for owner, attr_name, had_in_dict, raw_attr in reversed(saved):
        if had_in_dict:
            setattr(owner, attr_name, raw_attr)
        elif hasattr(owner, attr_name):
            delattr(owner, attr_name)


@contextmanager
def applied_patches(
    agent_ref: str,
    specs: list[PatchSpec],
) -> Iterator[tuple[Any, Sandbox, Any, set[str]]]:
    """Patch fake:/watch: targets before importing the agent, then restore everything."""
    if ":" not in agent_ref:
        raise ValueError(f"Invalid agent reference '{agent_ref}'. Expected 'module:function'.")

    agent_module_path, func_name = agent_ref.split(":", 1)
    if agent_module_path in sys.modules:
        raise ValueError(
            f"Agent module '{agent_module_path}' was already imported before patching. "
            "ToolProof must apply fake:/watch: rules before the agent module loads."
        )

    holder = _SandboxHolder(sandbox=Sandbox())
    saved: list[tuple[Any, str, bool, Any]] = []
    known_names = {spec.name for spec in specs}

    try:
        for spec in specs:
            owner, attr_name, current_attr = _resolve_owner_and_attr(
                spec.module_path, spec.attr_path
            )
            owner_dict = getattr(owner, "__dict__", {})
            had_in_dict = attr_name in owner_dict
            raw_attr = owner_dict[attr_name] if had_in_dict else current_attr
            saved.append((owner, attr_name, had_in_dict, raw_attr))
            replacement = _make_wrapper(spec, holder, current_attr, raw_attr)
            setattr(owner, attr_name, replacement)

        agent_module = importlib.import_module(agent_module_path)
        agent_func = getattr(agent_module, func_name, None)
        if agent_func is None or not callable(agent_func):
            raise ValueError(f"Callable '{func_name}' not found in module '{agent_module_path}'.")

        existing_sandbox = getattr(agent_module, "sandbox", None)
        if isinstance(existing_sandbox, Sandbox):
            holder.sandbox = existing_sandbox

        reset_agent = getattr(agent_module, "reset_agent", None)
        if not callable(reset_agent):
            reset_agent = None

        yield agent_func, holder.sandbox, reset_agent, known_names
    finally:
        _restore_all(saved)


def _is_allowed_destination(host: str, port: int | None, allow_patterns: list[str]) -> bool:
    clean_host = host.strip().rstrip(".").lower()
    if clean_host in ("", "localhost"):
        return True
    try:
        if ipaddress.ip_address(clean_host).is_loopback:
            return True
    except ValueError:
        pass

    host_port = f"{clean_host}:{port}" if port is not None else clean_host
    for pattern in allow_patterns:
        pat = pattern.strip().rstrip(".").lower()
        if not pat:
            continue
        if fnmatch.fnmatch(clean_host, pat) or fnmatch.fnmatch(host_port, pat):
            return True
    return False


def _raise_if_blocked(address: Any, allow_patterns: list[str]) -> None:
    if not isinstance(address, tuple) or not address:
        return
    raw_host = address[0]
    if not isinstance(raw_host, str):
        return
    raw_port = address[1] if len(address) > 1 and isinstance(address[1], int) else None
    if _is_allowed_destination(raw_host, raw_port, allow_patterns):
        return
    dest = f"{raw_host}:{raw_port}" if raw_port is not None else raw_host
    raise NetworkBlockedError(
        f"Blocked outbound network call to '{dest}'. "
        "Add it to fake:, allow_hosts:, or pass --allow-network."
    )


@contextmanager
def block_network_access(
    enabled: bool = True,
    allow_hosts: list[str] | None = None,
) -> Iterator[None]:
    """Block outbound sockets during tests while allowing local loopback for Windows asyncio."""
    if not enabled:
        yield
        return

    patterns = list(allow_hosts or [])
    orig_connect = socket.socket.connect
    orig_connect_ex = socket.socket.connect_ex
    orig_create_connection = socket.create_connection

    def guarded_connect(self: socket.socket, address: Any) -> Any:
        _raise_if_blocked(address, patterns)
        return orig_connect(self, address)

    def guarded_connect_ex(self: socket.socket, address: Any) -> Any:
        _raise_if_blocked(address, patterns)
        return orig_connect_ex(self, address)

    def guarded_create_connection(address: Any, *args: Any, **kwargs: Any) -> socket.socket:
        _raise_if_blocked(address, patterns)
        return orig_create_connection(address, *args, **kwargs)

    socket.socket.connect = guarded_connect  # type: ignore[method-assign]
    socket.socket.connect_ex = guarded_connect_ex  # type: ignore[method-assign]
    socket.create_connection = guarded_create_connection  # type: ignore[assignment]
    try:
        yield
    finally:
        socket.socket.connect = orig_connect  # type: ignore[method-assign]
        socket.socket.connect_ex = orig_connect_ex  # type: ignore[method-assign]
        socket.create_connection = orig_create_connection  # type: ignore[assignment]

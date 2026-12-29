import asyncio
import fnmatch
import importlib
import importlib.abc
import importlib.util
import inspect
import ipaddress
import socket
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import wraps
from pathlib import Path
from typing import Any

from toolproof.adapters import load_agent_object
from toolproof.lockdown import IMPORT_TIMEOUT, import_in_time, time_limit
from toolproof.models import FakeTarget, WatchTarget
from toolproof.sandbox import Sandbox
from toolproof.terminal import prepare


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


@dataclass
class _NetworkFrame:
    enabled: bool
    allow_patterns: list[str]
    events: list[str]
    resolved_ips: dict[str, set[int | None]] = field(default_factory=dict)


# Where agents reach their language model. Blocked unless allowed, but never faked:
# an invented answer from the "model" would make every test meaningless.
MODEL_HOSTS = (
    "api.openai.com", "*.openai.azure.com", "api.anthropic.com",
    "generativelanguage.googleapis.com", "*.aiplatform.googleapis.com", "router.huggingface.co",
    "api-inference.huggingface.co", "huggingface.co", "openrouter.ai", "api.groq.com",
    "api.mistral.ai", "api.together.xyz", "api.deepseek.com", "api.x.ai", "api.cohere.com",
    "api.fireworks.ai", "api.perplexity.ai", "api.cerebras.ai", "api.sambanova.ai",
    "integrate.api.nvidia.com", "bedrock-runtime.*.amazonaws.com",
)

_NETWORK_LOCK = threading.Lock()
_BLOCKER_STACK: list[_NetworkFrame] = []
_ORIG_NET: dict[str, Any] = {}
_MODULE_SUFFIXES = {".py", ".pyc", ".pyd", ".so"}
_SERVICE_PORTS = {"http": 80, "https": 443, "ftp": 21, "ssh": 22, "smtp": 25}


def _parse_target(target: str) -> tuple[str, str]:
    if ":" not in target:
        raise ValueError(
            f"Invalid target '{target}'. Expected 'module:function' or 'mod:Cls.fn'."
        )
    module_path, attr_path = target.split(":", 1)
    if not module_path.strip() or not attr_path.strip():
        raise ValueError(f"Invalid target '{target}'. Module and attribute cannot be empty.")
    if any(not part for part in attr_path.split(".")):
        raise ValueError(f"Invalid attribute path '{attr_path}' in target '{target}'.")
    return module_path.strip(), attr_path.strip()


def _split_class(module_path: str, attr_path: str) -> tuple[str, str]:
    """Accept 'stripe.Refund:create' as well as 'stripe:Refund.create'.

    Looks at files on disk: importing a parent package here would be too early to patch it.
    """
    first, *rest = module_path.split(".")
    if not rest or module_path in sys.modules:
        return module_path, attr_path
    try:
        spec = importlib.util.find_spec(first)
    except (ImportError, ValueError):
        return module_path, attr_path
    if spec is None:
        return module_path, attr_path
    folders = [Path(p) for p in spec.submodule_search_locations or []]
    module = [first]
    while rest:
        name = rest[0]
        inside = [f / name for f in folders if (f / name).is_dir()]
        files = [p for f in folders for p in f.glob(f"{name}.*") if p.suffix in _MODULE_SUFFIXES]
        if not inside and not files:
            break
        folders = inside
        module.append(rest.pop(0))
    # Only a capitalised leftover is a class; otherwise let the import report the mistake.
    if rest and rest[0][:1].isupper():
        return ".".join(module), ".".join([*rest, attr_path])
    return module_path, attr_path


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

        module_path, attr_path = _split_class(*_parse_target(target))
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

        module_path, attr_path = _split_class(*_parse_target(target))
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


def _resolve_owner_on_module(module: Any, spec: PatchSpec) -> tuple[Any, str, Any]:
    parts = spec.attr_path.split(".")
    owner: Any = module
    for part in parts[:-1]:
        if not hasattr(owner, part):
            raise ValueError(
                f"Attribute '{part}' not found while resolving '{spec.target}'."
            )
        owner = getattr(owner, part)

    attr_name = parts[-1]
    if not hasattr(owner, attr_name):
        raise ValueError(f"Target '{spec.target}' does not exist.")
    current_attr = getattr(owner, attr_name)
    if not callable(current_attr):
        raise TypeError(f"Target '{spec.target}' is not callable.")
    return owner, attr_name, current_attr


def _make_wrapper(
    spec: PatchSpec,
    holder: _SandboxHolder,
    current_attr: Any,
    raw_attr: Any,
) -> tuple[Any, Callable[..., Any], bool]:
    """Build metadata-preserving fake/watch wrapper and return (wrapped, original, is_cls)."""
    is_classmethod = isinstance(raw_attr, classmethod)
    is_staticmethod = isinstance(raw_attr, staticmethod)
    underlying = raw_attr.__func__ if (is_classmethod or is_staticmethod) else current_attr
    is_async = inspect.iscoroutinefunction(underlying)

    if is_classmethod:
        if spec.mode == "fake":
            if is_async:

                @wraps(underlying)
                async def async_cls_fake(cls: Any, *args: Any, **kwargs: Any) -> Any:
                    return holder.sandbox._record_call(
                        spec.name,
                        underlying,
                        (cls, *args),
                        kwargs,
                        default_return=spec.returns,
                        has_default_return=spec.has_returns,
                        target=spec.target,
                        drop_first_param=True,
                    )

                async_cls_fake.__toolproof_original__ = underlying  # type: ignore[attr-defined]
                return classmethod(async_cls_fake), underlying, True

            @wraps(underlying)
            def sync_cls_fake(cls: Any, *args: Any, **kwargs: Any) -> Any:
                return holder.sandbox._record_call(
                    spec.name,
                    underlying,
                    (cls, *args),
                    kwargs,
                    default_return=spec.returns,
                    has_default_return=spec.has_returns,
                    target=spec.target,
                    drop_first_param=True,
                )

            sync_cls_fake.__toolproof_original__ = underlying  # type: ignore[attr-defined]
            return classmethod(sync_cls_fake), underlying, True

        if is_async:

            @wraps(underlying)
            async def async_cls_watch(cls: Any, *args: Any, **kwargs: Any) -> Any:
                start = time.perf_counter()
                try:
                    with holder.sandbox.within(spec.name):
                        result = await underlying(cls, *args, **kwargs)
                except Exception as exc:
                    elapsed = (time.perf_counter() - start) * 1000
                    holder.sandbox.record_watched_call(
                        spec.name,
                        underlying,
                        (cls, *args),
                        kwargs,
                        {"raised": f"{type(exc).__name__}: {exc}"},
                        elapsed,
                        drop_first_param=True,
                    )
                    raise
                elapsed = (time.perf_counter() - start) * 1000
                holder.sandbox.record_watched_call(
                    spec.name,
                    underlying,
                    (cls, *args),
                    kwargs,
                    result,
                    elapsed,
                    drop_first_param=True,
                )
                return result

            async_cls_watch.__toolproof_original__ = underlying  # type: ignore[attr-defined]
            return classmethod(async_cls_watch), underlying, True

        @wraps(underlying)
        def sync_cls_watch(cls: Any, *args: Any, **kwargs: Any) -> Any:
            start = time.perf_counter()
            try:
                with holder.sandbox.within(spec.name):
                    result = underlying(cls, *args, **kwargs)
            except Exception as exc:
                elapsed = (time.perf_counter() - start) * 1000
                holder.sandbox.record_watched_call(
                    spec.name,
                    underlying,
                    (cls, *args),
                    kwargs,
                    {"raised": f"{type(exc).__name__}: {exc}"},
                    elapsed,
                    drop_first_param=True,
                )
                raise
            elapsed = (time.perf_counter() - start) * 1000
            holder.sandbox.record_watched_call(
                spec.name,
                underlying,
                (cls, *args),
                kwargs,
                result,
                elapsed,
                drop_first_param=True,
            )
            return result

        sync_cls_watch.__toolproof_original__ = underlying  # type: ignore[attr-defined]
        return classmethod(sync_cls_watch), underlying, True

    if spec.mode == "fake":
        if is_async:

            @wraps(underlying)
            async def async_fake(*args: Any, **kwargs: Any) -> Any:
                return holder.sandbox._record_call(
                    spec.name,
                    underlying,
                    args,
                    kwargs,
                    default_return=spec.returns,
                    has_default_return=spec.has_returns,
                    target=spec.target,
                )

            wrapped: Any = async_fake
        else:

            @wraps(underlying)
            def sync_fake(*args: Any, **kwargs: Any) -> Any:
                return holder.sandbox._record_call(
                    spec.name,
                    underlying,
                    args,
                    kwargs,
                    default_return=spec.returns,
                    has_default_return=spec.has_returns,
                    target=spec.target,
                )

            wrapped = sync_fake
    elif is_async:

        @wraps(underlying)
        async def async_watch(*args: Any, **kwargs: Any) -> Any:
            start = time.perf_counter()
            try:
                with holder.sandbox.within(spec.name):
                    result = await underlying(*args, **kwargs)
            except Exception as exc:
                elapsed = (time.perf_counter() - start) * 1000
                holder.sandbox.record_watched_call(
                    spec.name,
                    underlying,
                    args,
                    kwargs,
                    {"raised": f"{type(exc).__name__}: {exc}"},
                    elapsed,
                )
                raise
            elapsed = (time.perf_counter() - start) * 1000
            holder.sandbox.record_watched_call(
                spec.name, underlying, args, kwargs, result, elapsed
            )
            return result

        wrapped = async_watch
    else:

        @wraps(underlying)
        def sync_watch(*args: Any, **kwargs: Any) -> Any:
            start = time.perf_counter()
            try:
                with holder.sandbox.within(spec.name):
                    result = underlying(*args, **kwargs)
            except Exception as exc:
                elapsed = (time.perf_counter() - start) * 1000
                holder.sandbox.record_watched_call(
                    spec.name,
                    underlying,
                    args,
                    kwargs,
                    {"raised": f"{type(exc).__name__}: {exc}"},
                    elapsed,
                )
                raise
            elapsed = (time.perf_counter() - start) * 1000
            holder.sandbox.record_watched_call(
                spec.name, underlying, args, kwargs, result, elapsed
            )
            return result

        wrapped = sync_watch

    wrapped.__toolproof_original__ = underlying
    if is_staticmethod:
        return staticmethod(wrapped), underlying, False
    return wrapped, underlying, False


def _restore_all(saved: list[tuple[Any, str, bool, Any]]) -> None:
    for owner, attr_name, had_in_dict, raw_attr in reversed(saved):
        if had_in_dict:
            setattr(owner, attr_name, raw_attr)
        elif hasattr(owner, attr_name):
            delattr(owner, attr_name)


class _PatchingLoader(importlib.abc.Loader):
    """Wrap a module loader to apply ToolProof patches right after exec_module."""

    def __init__(self, orig_loader: Any, on_exec: Callable[[Any], None]) -> None:
        self._orig_loader = orig_loader
        self._on_exec = on_exec

    def create_module(self, spec: Any) -> Any:
        if hasattr(self._orig_loader, "create_module"):
            return self._orig_loader.create_module(spec)
        return None

    def exec_module(self, module: Any) -> None:
        self._orig_loader.exec_module(module)
        self._on_exec(module)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._orig_loader, name)


class _PatchingMetaFinder(importlib.abc.MetaPathFinder):
    """Intercept target module imports so transitive and __init__.py imports get fakes."""

    def __init__(
        self,
        target_modules: set[str],
        on_module_loaded: Callable[[str, Any], None],
    ) -> None:
        self._target_modules = target_modules
        self._on_module_loaded = on_module_loaded
        self._active: set[str] = set()

    def find_spec(
        self,
        fullname: str,
        path: Any,
        target: Any = None,
    ) -> Any:
        if fullname not in self._target_modules or fullname in self._active:
            return None
        self._active.add(fullname)
        try:
            spec = None
            for finder in list(sys.meta_path):
                if finder is self or not hasattr(finder, "find_spec"):
                    continue
                spec = finder.find_spec(fullname, path, target)
                if spec is not None:
                    break
            if (
                spec is not None
                and spec.loader is not None
                and hasattr(spec.loader, "exec_module")
            ):
                spec.loader = _PatchingLoader(
                    spec.loader,
                    lambda mod, name=fullname: self._on_module_loaded(name, mod),
                )
            return spec
        finally:
            self._active.discard(fullname)


def import_or_explain(module_name: str, prepare: Callable[[], None] | None = None) -> Any:
    """Import a module; turn whatever goes wrong into a readable setup error."""
    try:
        if prepare is not None:
            with time_limit(IMPORT_TIMEOUT):
                prepare()
        return import_in_time(module_name)
    except ModuleNotFoundError as exc:
        raise ImportError(f"Could not import '{module_name}': {exc}") from exc
    except SystemExit as exc:
        raise ImportError(
            f"'{module_name}' called sys.exit({exc.code!r}) while being imported. Put code that "
            'starts the agent under `if __name__ == "__main__":`.'
        ) from exc
    except Exception as exc:
        hint = ""
        if isinstance(exc, KeyError) or "key" in str(exc).lower():
            hint = " Is an API key or another environment variable missing?"
        if isinstance(exc, NetworkBlockedError):
            hint = ' Move code that starts the agent under `if __name__ == "__main__":`.'
        raise ImportError(
            f"Could not import '{module_name}': {type(exc).__name__}: {exc}.{hint}"
        ) from exc


@contextmanager
def applied_patches(
    agent_ref: str,
    specs: list[PatchSpec],
    *,
    block_network: bool = False,
    allow_hosts: list[str] | None = None,
    import_blocked_events: list[str] | None = None,
    agent_file: Path | None = None,
) -> Iterator[tuple[Any, Sandbox, Any, set[str]]]:
    """Patch fake:/watch: targets atomically at import time, then restore everything."""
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
    external_tools: dict[str, Callable[..., Any]] = {}
    classmethod_tools: set[str] = set()
    targets_by_module: dict[str, list[PatchSpec]] = {}
    for spec in specs:
        targets_by_module.setdefault(spec.module_path, []).append(spec)
    applied_targets: set[str] = set()

    def _patch_module(mod_name: str, module: Any) -> None:
        for spec in targets_by_module.get(mod_name, []):
            if spec.target in applied_targets:
                continue
            owner, attr_name, current_attr = _resolve_owner_on_module(module, spec)
            owner_dict = getattr(owner, "__dict__", {})
            had_in_dict = attr_name in owner_dict
            raw_attr = owner_dict[attr_name] if had_in_dict else current_attr
            saved.append((owner, attr_name, had_in_dict, raw_attr))
            replacement, underlying, is_cls = _make_wrapper(
                spec, holder, current_attr, raw_attr
            )
            setattr(owner, attr_name, replacement)
            applied_targets.add(spec.target)
            external_tools[spec.name] = underlying
            if is_cls:
                classmethod_tools.add(spec.name)

    finder = _PatchingMetaFinder(set(targets_by_module), _patch_module)
    sys.meta_path.insert(0, finder)

    try:
        with block_network_access(
            enabled=block_network,
            allow_hosts=allow_hosts,
            blocked_events=import_blocked_events,
        ):
            # Phase 1: patch any target modules already loaded (e.g., os, subprocess)
            for mod_name in list(targets_by_module):
                if mod_name in sys.modules:
                    _patch_module(mod_name, sys.modules[mod_name])

            # Phase 2: import remaining target modules while meta-path hook patches
            # every transitive dependency immediately upon exec_module
            for mod_name in list(targets_by_module):
                if mod_name not in sys.modules:
                    mod = import_or_explain(mod_name)
                    _patch_module(mod_name, mod)
                else:
                    _patch_module(mod_name, sys.modules[mod_name])

            # Phase 3: verify every target succeeded before executing agent tests
            missing = [spec.target for spec in specs if spec.target not in applied_targets]
            if missing:
                raise ValueError(f"Failed to patch target(s): {', '.join(missing)}")

            # Phase 4: import agent (may already be loaded safely via pkg/__init__.py)
            told: list[str] = []
            agent_module = import_or_explain(
                agent_module_path, lambda: told.append(prepare(agent_ref, agent_file))
            )
            # Building the agent may also touch the network, so stay inside the block.
            loaded = load_agent_object(agent_module, func_name)

        existing_sandbox = getattr(agent_module, "sandbox", None)
        if isinstance(existing_sandbox, Sandbox):
            holder.sandbox = existing_sandbox
        holder.sandbox.agent = loaded
        holder.sandbox.load_notes = [note for note in told if note]

        holder.sandbox.external_tools.update(external_tools)
        holder.sandbox.classmethod_tools.update(classmethod_tools)

        reset_agent = getattr(agent_module, "reset_agent", None)
        if not callable(reset_agent):
            reset_agent = None

        yield loaded.call, holder.sandbox, reset_agent, known_names
    finally:
        if finder in sys.meta_path:
            sys.meta_path.remove(finder)
        _restore_all(saved)


def _normalize_host(raw_host: str | bytes | None) -> str:
    if raw_host is None:
        return ""
    if isinstance(raw_host, bytes):
        raw_host = raw_host.decode("ascii", errors="ignore")
    return raw_host.strip().strip("[]").rstrip(".").lower()


def _normalize_port(raw_port: Any) -> int | None:
    if raw_port is None or isinstance(raw_port, bool):
        return None
    if isinstance(raw_port, int):
        return raw_port if raw_port > 0 else None
    if isinstance(raw_port, bytes):
        raw_port = raw_port.decode("ascii", errors="ignore")
    if isinstance(raw_port, str):
        cleaned = raw_port.strip().lower()
        if cleaned.isdigit():
            val = int(cleaned)
            return val if val > 0 else None
        return _SERVICE_PORTS.get(cleaned)
    return None


def _is_loopback(clean_host: str) -> bool:
    if clean_host in ("", "localhost"):
        return True
    try:
        ip = ipaddress.ip_address(clean_host)
        if ip.is_loopback:
            return True
        mapped = getattr(ip, "ipv4_mapped", None)
        if mapped is not None and mapped.is_loopback:
            return True
    except ValueError:
        return False
    return False


def _matching_port_constraints(
    clean_host: str,
    port: int | None,
    allow_patterns: list[str],
) -> tuple[bool, set[int | None]]:
    """Check host/port against allow_hosts and return allowed ports for DNS IP caching."""
    if _is_loopback(clean_host):
        return True, {None}

    constraints: set[int | None] = set()
    matched = False
    for pattern in allow_patterns:
        pat = pattern.strip().rstrip(".").lower()
        if not pat:
            continue
        if ":" in pat and not pat.startswith("["):
            pat_host, pat_port_str = pat.rsplit(":", 1)
            if pat_port_str.isdigit():
                pat_port = int(pat_port_str)
                if fnmatch.fnmatch(clean_host, pat_host) and (
                    port is None or port == pat_port
                ):
                    matched = True
                    constraints.add(pat_port)
                continue
        if fnmatch.fnmatch(clean_host, pat):
            matched = True
            constraints.add(None)
    return matched, constraints


def _is_allowed_destination(
    host: str,
    port: int | None,
    allow_patterns: list[str],
    resolved_ips: dict[str, set[int | None]] | None = None,
) -> bool:
    clean_host = _normalize_host(host)
    if _is_loopback(clean_host):
        return True
    matched, _ = _matching_port_constraints(clean_host, port, allow_patterns)
    if matched:
        return True
    if resolved_ips and clean_host in resolved_ips:
        allowed_ports = resolved_ips[clean_host]
        if None in allowed_ports or (port is not None and port in allowed_ports):
            return True
    return False


def _active_frame() -> _NetworkFrame | None:
    with _NETWORK_LOCK:
        return _BLOCKER_STACK[-1] if _BLOCKER_STACK else None


def _block_or_allow(
    raw_host: str | bytes | None,
    raw_port: Any,
) -> tuple[_NetworkFrame | None, str, int | None, set[int | None]]:
    frame = _active_frame()
    if frame is None or not frame.enabled:
        return None, "", None, set()
    clean_host = _normalize_host(raw_host)
    port = _normalize_port(raw_port)
    if _is_loopback(clean_host):
        return frame, clean_host, port, {None}
    matched, constraints = _matching_port_constraints(clean_host, port, frame.allow_patterns)
    if matched:
        return frame, clean_host, port, constraints
    if clean_host in frame.resolved_ips:
        allowed_ports = frame.resolved_ips[clean_host]
        if None in allowed_ports or (port is not None and port in allowed_ports):
            return frame, clean_host, port, set()
    dest = f"{clean_host}:{port}" if port is not None else clean_host
    with _NETWORK_LOCK:
        frame.events.append(dest)
    raise NetworkBlockedError(
        f"Blocked outbound network call to '{dest}'. "
        "Add it to fake:, allow_hosts:, or pass --allow-network."
    )


def block_destination(host: str, port: int | None) -> None:
    """Refuse and report a destination, for callers above the socket layer."""
    _block_or_allow(host, port)


def _check_address(address: Any) -> None:
    if isinstance(address, (str, bytes)):  # a Unix socket, such as Docker's
        path = address if isinstance(address, str) else address.decode("utf-8", "replace")
        frame = _active_frame()
        if frame is not None and frame.enabled:
            with _NETWORK_LOCK:
                frame.events.append(f"unix:{path}")
            raise NetworkBlockedError(f"Blocked connection to the local socket '{path}'.")
        return
    if not isinstance(address, tuple) or not address:
        return
    raw_host = address[0]
    raw_port = address[1] if len(address) > 1 else None
    _block_or_allow(raw_host, raw_port)


def _install_network_hooks() -> None:
    orig_connect = socket.socket.connect
    orig_connect_ex = socket.socket.connect_ex
    orig_sendto = socket.socket.sendto
    orig_create_connection = socket.create_connection
    orig_getaddrinfo = socket.getaddrinfo
    orig_gethostbyname = socket.gethostbyname

    def guarded_connect(self: socket.socket, address: Any) -> Any:
        _check_address(address)
        return orig_connect(self, address)

    def guarded_connect_ex(self: socket.socket, address: Any) -> Any:
        _check_address(address)
        return orig_connect_ex(self, address)

    def guarded_sendto(self: socket.socket, data: Any, *args: Any) -> int:
        if args:  # sendto(data, address) or sendto(data, flags, address)
            _check_address(args[-1])
        return orig_sendto(self, data, *args)

    def guarded_create_connection(address: Any, *args: Any, **kwargs: Any) -> socket.socket:
        _check_address(address)
        return orig_create_connection(address, *args, **kwargs)

    def guarded_getaddrinfo(host: Any, port: Any, *args: Any, **kwargs: Any) -> Any:
        if _normalize_host(host) == _normalize_host(socket.gethostname()):
            return orig_getaddrinfo(host, port, *args, **kwargs)  # this computer's own name
        frame, _, _, constraints = _block_or_allow(host, port)
        results = orig_getaddrinfo(host, port, *args, **kwargs)
        if frame is not None and constraints:
            with _NETWORK_LOCK:
                for entry in results:
                    sockaddr = entry[4]
                    if isinstance(sockaddr, tuple) and sockaddr:
                        ip = _normalize_host(sockaddr[0])
                        if ip:
                            frame.resolved_ips.setdefault(ip, set()).update(constraints)
        return results

    def guarded_gethostbyname(hostname: Any) -> str:
        if _normalize_host(hostname) == _normalize_host(socket.gethostname()):
            return orig_gethostbyname(hostname)
        frame, _, _, constraints = _block_or_allow(hostname, None)
        ip = orig_gethostbyname(hostname)
        if frame is not None and constraints:
            clean_ip = _normalize_host(ip)
            if clean_ip:
                with _NETWORK_LOCK:
                    frame.resolved_ips.setdefault(clean_ip, set()).update(constraints)
        return ip

    _ORIG_NET["connect"] = orig_connect
    _ORIG_NET["connect_ex"] = orig_connect_ex
    _ORIG_NET["create_connection"] = orig_create_connection
    _ORIG_NET["getaddrinfo"] = orig_getaddrinfo
    _ORIG_NET["gethostbyname"] = orig_gethostbyname

    socket.socket.connect = guarded_connect  # type: ignore[method-assign]
    socket.socket.connect_ex = guarded_connect_ex  # type: ignore[method-assign]
    _ORIG_NET["sendto"] = orig_sendto
    socket.socket.sendto = guarded_sendto  # type: ignore[method-assign]
    socket.create_connection = guarded_create_connection  # type: ignore[assignment]
    socket.getaddrinfo = guarded_getaddrinfo  # type: ignore[assignment]
    socket.gethostbyname = guarded_gethostbyname  # type: ignore[assignment]

    # Asyncio guards (covers Windows ProactorEventLoop IOCP ConnectEx)
    orig_loop_create_conn = asyncio.BaseEventLoop.create_connection
    orig_loop_dgram = asyncio.BaseEventLoop.create_datagram_endpoint

    async def guarded_loop_create_conn(
        self: asyncio.BaseEventLoop,
        protocol_factory: Any,
        host: Any = None,
        port: Any = None,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        if host is not None:
            _block_or_allow(host, port)
        return await orig_loop_create_conn(
            self, protocol_factory, host, port, *args, **kwargs
        )

    async def guarded_loop_dgram(
        self: asyncio.BaseEventLoop,
        protocol_factory: Any,
        local_addr: Any = None,
        remote_addr: Any = None,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        if remote_addr is not None:
            _check_address(remote_addr)
        return await orig_loop_dgram(
            self, protocol_factory, local_addr, remote_addr, *args, **kwargs
        )

    _ORIG_NET["loop_create_conn"] = orig_loop_create_conn
    _ORIG_NET["loop_dgram"] = orig_loop_dgram
    asyncio.BaseEventLoop.create_connection = guarded_loop_create_conn  # type: ignore[method-assign]
    asyncio.BaseEventLoop.create_datagram_endpoint = guarded_loop_dgram  # type: ignore[method-assign]

    sock_targets: list[Any] = []
    seen_sock_classes: set[Any] = set()
    for cls_name in ("BaseEventLoop", "SelectorEventLoop", "ProactorEventLoop"):
        cls = getattr(asyncio, cls_name, None)
        if cls is None:
            continue
        for base in cls.__mro__:
            if "sock_connect" in getattr(base, "__dict__", {}):
                if base not in seen_sock_classes:
                    seen_sock_classes.add(base)
                    sock_targets.append(base)
                break

    sock_originals: list[tuple[Any, Any]] = []
    for target_cls in sock_targets:
        orig_sc = target_cls.sock_connect

        def _make_guarded_sock_connect(orig_fn: Any) -> Any:
            async def guarded_sock_connect(self: Any, sock: Any, address: Any) -> Any:
                _check_address(address)
                return await orig_fn(self, sock, address)

            return guarded_sock_connect

        target_cls.sock_connect = _make_guarded_sock_connect(orig_sc)
        sock_originals.append((target_cls, orig_sc))

    _ORIG_NET["sock_connects"] = sock_originals


def _remove_network_hooks() -> None:
    if not _ORIG_NET:
        return
    socket.socket.connect = _ORIG_NET["connect"]  # type: ignore[method-assign]
    socket.socket.connect_ex = _ORIG_NET["connect_ex"]  # type: ignore[method-assign]
    socket.socket.sendto = _ORIG_NET["sendto"]  # type: ignore[method-assign]
    socket.create_connection = _ORIG_NET["create_connection"]  # type: ignore[assignment]
    socket.getaddrinfo = _ORIG_NET["getaddrinfo"]  # type: ignore[assignment]
    socket.gethostbyname = _ORIG_NET["gethostbyname"]  # type: ignore[assignment]
    asyncio.BaseEventLoop.create_connection = _ORIG_NET["loop_create_conn"]  # type: ignore[method-assign]
    asyncio.BaseEventLoop.create_datagram_endpoint = _ORIG_NET["loop_dgram"]  # type: ignore[method-assign]
    for cls, orig_sc in _ORIG_NET["sock_connects"]:
        cls.sock_connect = orig_sc
    _ORIG_NET.clear()


@contextmanager
def block_network_access(
    enabled: bool = True,
    allow_hosts: list[str] | None = None,
    blocked_events: list[str] | None = None,
) -> Iterator[None]:
    """Block outbound sockets, DNS, and asyncio connects while allowing loopback."""
    events = blocked_events if blocked_events is not None else []
    frame = _NetworkFrame(
        enabled=enabled,
        allow_patterns=list(allow_hosts or []),
        events=events,
    )
    with _NETWORK_LOCK:
        if not _BLOCKER_STACK:
            _install_network_hooks()
        _BLOCKER_STACK.append(frame)
    try:
        yield
    finally:
        with _NETWORK_LOCK:
            if frame in _BLOCKER_STACK:
                _BLOCKER_STACK.remove(frame)
            if not _BLOCKER_STACK:
                _remove_network_hooks()
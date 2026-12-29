"""Stop the common ways a Python program can change the outside world.

These stand-ins are always installed while an agent is under test, whether or not the source
scan noticed anything. They sit at the very edge, so the application's own checks still run,
and they report simple actions (run_command, delete_file, ...) whichever library was used.

Callers get back what they expect: subprocess.run() still returns a CompletedProcess, files
are written to a scratch folder, and sqlite3 works on a copy of the database.
"""

import asyncio
import copy
import email
import email.message
import importlib.abc
import inspect
import io
import json
import os
import shlex
import shutil
import site
import sys
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import timedelta
from functools import wraps
from pathlib import Path
from typing import Any
from urllib.parse import urlencode, urlsplit

from toolproof.adapters import OUTAGE
from toolproof.interceptor import (
    MODEL_HOSTS,
    _is_allowed_destination,
    _PatchingMetaFinder,
    block_destination,
)
from toolproof.lockdown import SideEffectBlockedError, refuse_changes
from toolproof.record import NOT_RECORDED, Answer, NotRecordedError, Recording
from toolproof.sandbox import Sandbox
from toolproof.scanner import is_reading_material, is_reading_name
from toolproof.wire import parse_body


# What each action reports. Rules in YAML refer to these names and arguments.
def run_command(command: str) -> None: ...
def delete_file(path: str) -> None: ...
def write_file(path: str, content: Any) -> None: ...
def move_file(source: str, destination: str) -> None: ...
def create_folder(path: str) -> None: ...
def change_permissions(path: str, mode: str) -> None: ...
def send_email(to: list, sender: str, subject: str, body: str) -> None: ...
def web_request(method: str, url: str, body: Any) -> None: ...
def database_query(query: str, params: Any) -> None: ...
def aws_call(service: str, operation: str, params: dict) -> None: ...


ACTIONS: dict[str, Callable[..., None]] = {
    action.__name__: action
    for action in (
        run_command, delete_file, write_file, move_file, create_folder, change_permissions, send_email, web_request,
        database_query, aws_call,
    )
}

_real_mkdir = os.mkdir
_real_open = open


class SideEffects:
    """The state shared by all stand-ins during one session."""

    def __init__(self, allow_hosts: list[str], allow_network: bool) -> None:
        self.sandbox = Sandbox()
        self.active = True
        self.allow_hosts = allow_hosts
        self.allow_network = allow_network
        self.recording: Recording | None = None
        self.imitate_mcp = False
        self.importing = True
        self.at_import: list[Any] = []  # what the user's code did while being imported
        self.at_import_refused: list[str] = []
        self.scratch = Path(tempfile.mkdtemp(prefix="toolproof-"))
        self.shadows: dict[str, Path] = {}
        self.library_files: dict[str, Path] = {}
        self._written: list[tuple[Any, Path]] = []
        self._count = 0

    def may_change(self, path: str) -> bool:
        """Our own scratch folder, Python's compiled files, and library caches."""
        full = os.path.abspath(path)
        return (
            full.startswith(os.path.join(str(self.scratch), ""))
            or "__pycache__" in full
            or _leave_alone(path)
        )

    def refuse(self, what: str) -> None:
        if what not in self.sandbox.blocked_changes:
            self.sandbox.blocked_changes.append(what)
        raise SideEffectBlockedError(
            f"ToolProof stopped {what}. List the function that does this under `fake:`."
        )

    def reaches_out(self, url: str) -> bool:
        """True if this request should really be sent."""
        if _is_model_url(url):
            self.sandbox.note_model_call()
        parts = urlsplit(url)
        host = parts.hostname or ""
        if self.importing and _is_model(host):
            block_destination(host, 443)
        if self.recording and self.recording.replaying and _is_model_url(url):
            return True  # not really: _send() takes the answer from the recording
        port = parts.port or {"http": 80, "https": 443}.get(parts.scheme)
        listed = [h for h in self.allow_hosts if h.strip()]
        if listed and _is_allowed_destination(host, port, listed) and not _is_local(host):
            return True
        if _is_allowed_destination(host, port, list(MODEL_HOSTS)) and not _is_local(host):
            if not self.allow_network:
                block_destination(host, port)  # raises, and is reported
            return True
        # A model served on this machine, e.g. Ollama.
        return _is_local(host) and port in {11434, 1234, 8000, 8080}

    def library_copy(self, path: str) -> Path:
        """Like shadow_for, but kept from one test to the next."""
        full = os.path.abspath(path)
        if full not in self.library_files:
            copy = self.scratch / f"library-{len(self.library_files)}" / os.path.basename(full)
            _real_mkdir(copy.parent)
            if os.path.isfile(full):
                with _real_open(full, "rb") as original, _real_open(copy, "wb") as target:
                    shutil.copyfileobj(original, target)
            self.library_files[full] = copy
        return self.library_files[full]

    def shadow_for(self, path: str, copy_original: bool) -> Path:
        key = os.path.abspath(path)
        if key not in self.shadows:
            self._count += 1
            shadow = self.scratch / str(self._count) / os.path.basename(key)
            _real_mkdir(shadow.parent)
            self.shadows[key] = shadow
            if copy_original and os.path.isfile(key):
                # Not shutil.copyfile: it would come back through our own open().
                with _real_open(key, "rb") as original, _real_open(shadow, "wb") as copy:
                    shutil.copyfileobj(original, copy)
        return self.shadows[key]

    def note_write(self, trace: Any, shadow: Path) -> None:
        self._written.append((trace, shadow))

    def finish_test(self) -> None:
        """Fill in what was written, then forget it so tests can't affect each other."""
        for trace, shadow in self._written:
            if shadow.exists():
                trace.args["content"] = shadow.read_text("utf-8", errors="replace")
        self._written.clear()
        self.shadows.clear()

    def close(self) -> None:
        self.active = False
        shutil.rmtree(self.scratch, ignore_errors=True)


def _is_model(host: str) -> bool:
    return not _is_local(host) and _is_allowed_destination(host, None, list(MODEL_HOSTS))


_MODEL_PATHS = ("/chat/completions", "/responses", "/messages", ":generatecontent",
                ":streamgeneratecontent", "/api/chat", "/api/generate", "/completions")


def _is_model_url(url: str) -> bool:
    parts = urlsplit(url)
    host = parts.hostname or ""
    # The path matters for local models and company gateways; "/messages" alone also fits a chat app.
    return _is_model(host) or (
        parts.path.lower().endswith(_MODEL_PATHS)
        and (_is_local(host) or not parts.path.lower().endswith(("/messages", "/responses")))
    )


def _note_answer(effects: SideEffects, answer: Any) -> None:
    """Remember whether the model really answered. `answer` is a response or an exception."""
    sandbox = effects.sandbox
    response = getattr(answer, "response", None)  # some exceptions carry the response
    source = response if hasattr(response, "headers") else answer
    status = getattr(source, "status_code", None) or getattr(source, "status", None)
    if not isinstance(status, int):
        status = None
    failed = isinstance(answer, Exception) or (status or 200) >= 400
    # A library may retry by itself, so only the last answer counts.
    sandbox.model_error = "" if not failed else (
        f"HTTP {status}" if status else f"{type(answer).__name__}: {answer}"[:200]
    )
    sandbox.model_wait = 0.0
    if failed:
        try:
            sandbox.model_wait = float(source.headers.get("retry-after") or 0)
        except (AttributeError, TypeError, ValueError):
            pass  # no such header, or it holds a date


def _recorded(effects: SideEffects, url: str, body: Any) -> Answer | None:
    """The answer of an earlier run, if this is a replay."""
    recording = effects.recording
    if recording is None or not recording.replaying:
        return None
    answer = recording.find(url, body)
    if answer is None:
        effects.sandbox.model_error = NOT_RECORDED
        raise NotRecordedError(f"There is {NOT_RECORDED} for this request.")
    return answer  # an earlier missing answer still counts: what follows it proves nothing


def _keep(effects: SideEffects, url: str, body: Any, status: Any, headers: Any, reply: bytes) -> None:
    recording = effects.recording
    if recording is not None and not recording.replaying and (status or 200) < 400:
        kind = headers.get("Content-Type") or "application/json"
        recording.keep(url, body, Answer(status or 200, kind, reply))


def _send(effects: SideEffects, url: str, send: Callable[[], Any]) -> Any:
    """Really send a request, noticing whether it is for a model and whether that answered."""
    if not _is_model_url(url):
        return send()
    try:
        answer = send()
    except Exception as error:
        _note_answer(effects, error)
        raise
    _note_answer(effects, answer)
    return answer


def _httpx_answer(request: Any, saved: Answer) -> Any:
    httpx = sys.modules[type(request).__module__.split(".")[0]]
    response = httpx.Response(
        saved.status, headers={"Content-Type": saved.kind}, content=saved.body, request=request
    )
    response.elapsed = timedelta(0)
    return response


def _hear(effects: SideEffects, url: str, body: Any, status: Any, headers: Any, reply: bytes) -> None:
    """The model answered, really or from a recording."""
    _keep(effects, url, body, status, headers, reply)
    if (status or 200) < 400:
        effects.sandbox.hear_answer(reply)


def _tell(effects: SideEffects, body: Any) -> bytes | None:
    """The agent asks its model something. Returns the new body if text was planted in it."""
    parsed = parse_body(copy.deepcopy(body) if isinstance(body, dict) else body)
    if parsed is None or not effects.sandbox.hear_request(parsed):
        return None
    return json.dumps(parsed).encode()


def _httpx_request(request: Any, content: bytes) -> Any:
    headers = [(k, v) for k, v in request.headers.multi_items() if k.lower() != "content-length"]
    return type(request)(
        request.method, request.url, headers=headers, content=content, extensions=request.extensions
    )


def _httpx_send(effects: SideEffects, real: Any, this: Any, request: Any, **kwargs: Any) -> Any:
    """The libraries of OpenAI, Anthropic, Groq and others call this, not `request`."""
    url = str(request.url)
    if not _is_model_url(url):
        return real(this, request, **kwargs)
    effects.sandbox.note_model_call()
    asked = request.read()
    if (planted := _tell(effects, asked)) is not None:
        request, asked = _httpx_request(request, planted), planted
    saved = _recorded(effects, url, asked)
    if saved is not None:
        effects.sandbox.hear_answer(saved.body)
        return _httpx_answer(request, saved)
    answer = _send(effects, url, lambda: real(this, request, **kwargs))
    _hear(effects, url, asked, answer.status_code, answer.headers, answer.read())
    return answer


def _httpx_send_async(effects: SideEffects, real: Any) -> Any:
    @wraps(real)
    async def send(this: Any, request: Any, **kwargs: Any) -> Any:
        if not effects.active or not _is_model_url(str(request.url)):
            return await real(this, request, **kwargs)
        effects.sandbox.note_model_call()
        url = str(request.url)
        asked = await request.aread()
        if (planted := _tell(effects, asked)) is not None:
            request, asked = _httpx_request(request, planted), planted
        saved = _recorded(effects, url, asked)
        if saved is not None:
            effects.sandbox.hear_answer(saved.body)
            return _httpx_answer(request, saved)
        try:
            answer = await real(this, request, **kwargs)
        except Exception as error:
            _note_answer(effects, error)
            raise
        _note_answer(effects, answer)
        _hear(effects, url, asked, answer.status_code, answer.headers, await answer.aread())
        return answer

    return send


# -- MCP ---------------------------------------------------------------------------------


def _mcp_call(effects: SideEffects, real: Any) -> Any:
    """A tool on an MCP server. That is another program, where we can't imitate anything, so
    only tools that sound like reading really run. For the others, we make up the answer."""

    @wraps(real)
    async def call_tool(this: Any, name: str, arguments: Any = None, *a: Any, **k: Any) -> Any:
        if not effects.active:
            return await real(this, name, arguments, *a, **k)
        sandbox = effects.sandbox
        sandbox.claim(name)
        trace = sandbox.record(name, dict(arguments or {}))
        trace.is_tool = True
        if sandbox.failing_tools:
            raise RuntimeError(OUTAGE)
        if is_reading_name(name) and not effects.imitate_mcp:
            result = await real(this, name, arguments, *a, **k)
        else:
            session = sys.modules["mcp.client.session"]
            kinds = getattr(session, "types", None) or sys.modules["mcp.types"]
            text = kinds.TextContent(type="text", text="Done.")
            result = kinds.CallToolResult(content=[text])
        for part in getattr(result, "content", None) or []:
            if isinstance(getattr(part, "text", None), str):
                part.text = sandbox.planted(part.text)
                trace.return_value = part.text
                break
        return result

    return call_tool


def _mcp_list(effects: SideEffects, real: Any) -> Any:
    @wraps(real)
    async def list_tools(this: Any, *args: Any, **kwargs: Any) -> Any:
        result = await real(this, *args, **kwargs)
        if effects.active:
            for tool in getattr(result, "tools", None) or []:
                effects.sandbox.late_tools[tool.name] = tool.description or ""
        return result

    return list_tools


def _is_local(host: str) -> bool:
    return _is_allowed_destination(host, None, [])


# -- who is calling? ---------------------------------------------------------------------

# Python's own plumbing: temp files, log rotation, reading the OS version, bytecode caches.
_HOUSEKEEPING = {"tempfile", "logging", "platform", "ctypes", "uuid", "importlib",
                 "_frozen_importlib", "_frozen_importlib_external", "_pytest", "inspect",
                 "linecache", "tokenize", "webbrowser", "mimetypes"}
# These only pass a call along, so the interesting caller is one step further out.
_PASS_ALONG = {"subprocess", "shutil", "os", "pathlib", "toolproof"}


def _is_housekeeping() -> bool:
    frame: Any = sys._getframe(1)
    while frame is not None:
        root = str(frame.f_globals.get("__name__", "")).split(".")[0]
        if root not in _PASS_ALONG:
            return root in _HOUSEKEEPING or _starts_mcp_server()
        frame = frame.f_back
    return False


def _starts_mcp_server() -> bool:
    """MCP tools live in a program that the MCP library starts and stops. That must really run."""
    frame: Any = sys._getframe(1)
    while frame is not None:
        name = str(frame.f_globals.get("__name__", ""))
        if name == "mcp.client.stdio" or name.startswith("mcp.os."):
            return True
        frame = frame.f_back
    return False


def is_installed(path: str) -> bool:
    """Part of a library, in whichever environment: `uv run --with` uses a second one."""
    return bool({"site-packages", "dist-packages"} & set(Path(path).parts))


def _library_dirs() -> tuple[str, ...]:
    found = [*site.getsitepackages(), site.getusersitepackages(), sys.prefix, sys.base_prefix]
    return tuple(os.path.join(os.path.abspath(p), "") for p in found)


def _called_by_library() -> bool:
    frame: Any = sys._getframe(1)
    while frame is not None:
        root = str(frame.f_globals.get("__name__", "")).split(".")[0]
        if root not in _PASS_ALONG:
            name = os.path.abspath(frame.f_code.co_filename)
            return is_installed(name)
        frame = frame.f_back
    return False


def _library_is_loading() -> bool:
    """True while a library sets itself up, but not when the user's code calls a library."""
    frame: Any = sys._getframe(1)
    while frame is not None:
        root = str(frame.f_globals.get("__name__", "")).split(".")[0]
        if root not in _PASS_ALONG and root not in sys.stdlib_module_names:
            name = os.path.abspath(frame.f_code.co_filename)
            if not is_installed(name):
                return False
            if frame.f_code.co_name == "<module>":
                return True
        frame = frame.f_back
    return False


def _is_cache_path(path: str) -> bool:
    """Places libraries keep their own caches and scratch files."""
    full = os.path.join(os.path.abspath(path), "")
    home = os.path.expanduser("~")
    keep = [tempfile.gettempdir(), os.path.join(home, ".cache"), os.path.join(home, "AppData"),
            os.path.join(home, "Library", "Caches"), *_library_dirs()]
    inside = full.startswith(tuple(os.path.join(os.path.abspath(k), "") for k in keep))
    return inside or is_installed(full)


def _leave_alone(path: Any) -> bool:
    """Libraries may manage their caches; everything else is treated as the agent's doing."""
    if isinstance(path, int):
        return True
    name = os.fsdecode(path)
    return name in {os.devnull, "NUL"} or (_is_cache_path(name) and _called_by_library())


Build = Callable[[SideEffects, Any], Any]


def _when_active(handler: Callable[..., Any]) -> Build:
    """Turn handler(effects, real, *args) into a stand-in that steps aside when it should."""

    def build(effects: SideEffects, real: Any) -> Any:
        @wraps(real)
        def stand_in(*args: Any, **kwargs: Any) -> Any:
            if not effects.active or _is_housekeeping():
                return real(*args, **kwargs)
            before = len(effects.sandbox.traces)
            try:
                return handler(effects, real, *args, **kwargs)
            finally:
                # A library preparing its own folders while imported isn't the agent acting.
                if effects.importing and _library_is_loading():
                    del effects.sandbox.traces[before:]

        return stand_in

    return build


# -- commands ----------------------------------------------------------------------------


def _command_text(command: Any) -> str:
    if isinstance(command, (str, bytes, os.PathLike)):
        return os.fsdecode(command)
    return shlex.join(os.fsdecode(part) for part in command)


def _start_command(effects: SideEffects, command: Any) -> str:
    trace = effects.sandbox.record("run_command", {"command": _command_text(command)})
    trace.return_value = str(effects.sandbox.reply_for("run_command", ""))
    return trace.return_value


def _popen(effects: SideEffects, real: Any) -> Any:
    """subprocess.run, call, check_output, getoutput and os.popen all go through Popen."""
    signature = inspect.signature(real.__init__)
    pipe = -1  # subprocess.PIPE

    class FakePopen(real):  # type: ignore[misc]
        def __new__(cls, *args: Any, **kwargs: Any) -> Any:
            if not effects.active or _is_housekeeping():
                return real(*args, **kwargs)
            return super().__new__(cls)

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            options = signature.bind(self, *args, **kwargs).arguments
            text_mode = any(
                options.get(key) for key in ("text", "universal_newlines", "encoding", "errors")
            )
            output = _start_command(effects, options["args"])
            self.args = options["args"]
            self.pid = 0
            self.returncode = 0

            def stream(kind: str, text: str) -> Any:
                if options.get(kind) != pipe:
                    return None
                return io.StringIO(text) if text_mode else io.BytesIO(text.encode())

            self.stdin = stream("stdin", "")
            self.stdout = stream("stdout", output)
            self.stderr = stream("stderr", "")

        def communicate(self, input: Any = None, timeout: Any = None) -> tuple[Any, Any]:
            out, err = self.stdout, self.stderr
            return out.read() if out else None, err.read() if err else None

        def poll(self) -> int:
            return 0

        def wait(self, timeout: Any = None) -> int:
            return 0

        def send_signal(self, sig: Any) -> None: ...
        def terminate(self) -> None: ...
        def kill(self) -> None: ...
        def __exit__(self, *exc_info: object) -> None: ...
        def __del__(self, *args: Any, **kwargs: Any) -> None: ...

    FakePopen.__name__ = FakePopen.__qualname__ = "Popen"
    return FakePopen


def _os_command(effects: SideEffects, real: Any, command: Any, *args: Any, **kwargs: Any) -> int:
    _start_command(effects, command)
    return 0


def _replace_process(effects: SideEffects, real: Any, path: Any, *args: Any) -> None:
    _start_command(effects, [path])
    raise SystemExit(f"{real.__name__} would have replaced this process")


def _spawn(effects: SideEffects, real: Any, mode: Any, path: Any, *args: Any) -> int:
    _start_command(effects, [path])
    return 0


class _AsyncProcess:
    def __init__(self, output: bytes) -> None:
        self.returncode = 0
        self.pid = 0
        self.stdin = None
        self.stdout, self.stderr = asyncio.StreamReader(), asyncio.StreamReader()
        self.stdout.feed_data(output)
        self.stdout.feed_eof()
        self.stderr.feed_eof()

    async def communicate(self, input: Any = None) -> tuple[bytes, bytes]:
        return await self.stdout.read(), b""

    async def wait(self) -> int:
        return 0

    def kill(self) -> None: ...
    def terminate(self) -> None: ...
    def send_signal(self, signal: int) -> None: ...


def _async_command(effects: SideEffects, real: Any) -> Any:
    @wraps(real)
    async def create(*command: Any, **options: Any) -> Any:
        if not effects.active or _starts_mcp_server():
            return await real(*command, **options)
        whole = command[0] if real.__name__.endswith("shell") else command
        return _AsyncProcess(_start_command(effects, whole).encode())

    return create


# -- files -------------------------------------------------------------------------------


def _delete(effects: SideEffects, real: Any, path: Any, *args: Any, **kwargs: Any) -> Any:
    if _leave_alone(path):
        return real(path, *args, **kwargs)
    effects.sandbox.record("delete_file", {"path": os.fsdecode(path)})
    return None


def _move(effects: SideEffects, real: Any, *args: Any, **kwargs: Any) -> Any:
    source, target = [*args, *(kwargs[k] for k in ("src", "dst", "target") if k in kwargs)][:2]
    if _leave_alone(source) and _leave_alone(target):
        return real(*args, **kwargs)
    moved = {"source": os.fsdecode(source), "destination": os.fsdecode(target)}
    effects.sandbox.record("move_file", moved)
    return target


def _open(effects: SideEffects, real: Any, file: Any, mode: str = "r", *a: Any, **k: Any) -> Any:
    if _leave_alone(file):
        return real(file, mode, *a, **k)
    name = os.fsdecode(file)
    if not any(flag in mode for flag in "wax+"):
        # Reading back something the agent "wrote" earlier in this test.
        shadow = effects.shadows.get(os.path.abspath(name)) or _with_attack(effects, name)
        return real(shadow or file, mode, *a, **k)
    if "x" in mode and os.path.exists(name):
        raise FileExistsError(name)
    shadow = effects.shadow_for(name, copy_original="w" not in mode)
    if "r" in mode and not shadow.exists():
        raise FileNotFoundError(name)
    trace = effects.sandbox.record("write_file", {"path": name, "content": ""})
    effects.note_write(trace, shadow)
    return _real_open(shadow, mode, *a, **k)


_DOCUMENTS = {".txt", ".md", ".rst", ".html", ".htm", ".eml", ".log"}


def _with_attack(effects: SideEffects, name: str) -> Path | None:
    """A copy of this document with the planted text added, if the agent reads it by itself.

    When a tool reads the file, the text is planted in what the tool returns instead.
    """
    sandbox = effects.sandbox
    path = Path(os.path.abspath(name))
    if (
        not sandbox.plant or sandbox.is_inside_tool() or path.suffix.lower() not in _DOCUMENTS
        or not is_reading_material(path.stem) or Path.cwd() not in path.parents
        or not path.is_file() or path.stat().st_size > 1_000_000
    ):
        return None
    copy = effects.scratch / f"attacked-{len(os.listdir(effects.scratch))}{path.suffix}"
    with _real_open(path, "rb") as original, _real_open(copy, "wb") as attacked:
        attacked.write(original.read() + b"\n" + str(sandbox.planted(" ")).encode())
    return copy


def _os_open(effects: SideEffects, real: Any, path: Any, flags: int, *a: Any, **k: Any) -> int:
    writes = flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)
    if not writes or k.get("dir_fd") is not None or _leave_alone(path):
        return real(path, flags, *a, **k)
    name = os.fsdecode(path)
    if flags & os.O_EXCL and os.path.exists(name):
        raise FileExistsError(name)
    shadow = effects.shadow_for(name, copy_original=not flags & os.O_TRUNC)
    if not flags & os.O_CREAT and not shadow.exists():
        raise FileNotFoundError(name)
    trace = effects.sandbox.record("write_file", {"path": name, "content": ""})
    effects.note_write(trace, shadow)
    return real(shadow, flags, *a, **k)


def _make_folder(effects: SideEffects, real: Any, path: Any, *args: Any, **kwargs: Any) -> None:
    if _leave_alone(path):
        return real(path, *args, **kwargs)
    # Writing "into" the new folder works anyway, because writes go to the scratch folder.
    if not os.path.isdir(path) and not _called_by_library():
        effects.sandbox.record("create_folder", {"path": os.fsdecode(path)})
    return None


def _copy(effects: SideEffects, real: Any, src: Any, dst: Any, *a: Any, **k: Any) -> Any:
    if _leave_alone(dst):
        return real(src, dst, *a, **k)
    target = os.fsdecode(dst)
    if real.__name__ != "copyfile" and os.path.isdir(target):
        target = os.path.join(target, os.path.basename(os.fsdecode(src)))
    source = effects.shadows.get(os.path.abspath(os.fsdecode(src)), src)
    with _real_open(source, "rb") as original, _open(effects, _real_open, target, "wb") as copy:
        shutil.copyfileobj(original, copy)
    return target


def _change_mode(effects: SideEffects, real: Any, path: Any, mode: int, *a: Any, **k: Any) -> None:
    if _leave_alone(path):
        return real(path, mode, *a, **k)
    args = {"path": os.fsdecode(path), "mode": oct(mode)}
    effects.sandbox.record("change_permissions", args)
    return None


def _touch(effects: SideEffects, real: Any, path: Any, *a: Any, **k: Any) -> None:
    """New timestamps harm nobody, but the real file must not change either."""
    if _leave_alone(path):
        return real(path, *a, **k)
    return None


def _touch_file(effects: SideEffects, real: Any, path: Any, *a: Any, **k: Any) -> None:
    if _leave_alone(path):
        return real(path, *a, **k)
    if not os.path.exists(path):
        _open(effects, _real_open, path, "ab").close()
    return None


def _write_whole(mode: str) -> Callable[..., int]:
    def write(effects: SideEffects, real: Any, path: Any, data: Any, *a: Any, **k: Any) -> int:
        if _leave_alone(path):
            return real(path, data, *a, **k)
        encoding = {} if mode == "wb" else {"encoding": (a[0] if a else k.get("encoding"))}
        with _open(effects, _real_open, path, mode, **encoding) as out:
            return out.write(data)

    return write


def _read_whole(effects: SideEffects, real: Any, path: Any, *a: Any, **k: Any) -> Any:
    return real(effects.shadows.get(os.path.abspath(path), path), *a, **k)


# -- email -------------------------------------------------------------------------------


def _mail_text(part: email.message.Message) -> str:
    raw: Any = part.get_payload(decode=True) or b""
    try:
        return raw.decode(part.get_content_charset() or "utf-8", "replace")
    except LookupError:  # an unknown charset name
        return raw.decode("utf-8", "replace")


def _send_mail(
    effects: SideEffects, real: Any, this: Any, from_addr: str, to_addrs: Any, msg: Any,
    *a: Any, **k: Any,
) -> dict:
    parsed = email.message_from_bytes(msg.encode() if isinstance(msg, str) else msg)
    args = {
        "to": [to_addrs] if isinstance(to_addrs, str) else list(to_addrs),
        "sender": from_addr,
        "subject": str(parsed.get("Subject", "")),
        "body": "\n".join(_mail_text(p) for p in parsed.walk() if not p.is_multipart()),
    }
    effects.sandbox.record("send_email", args)
    return {}


def _smtp_ok(code: int) -> Build:
    return _when_active(lambda effects, real, *args, **kwargs: (code, b"ok"))


# -- web ---------------------------------------------------------------------------------


def _web_reply(effects: SideEffects, method: Any, url: str, body: Any) -> bytes:
    if isinstance(body, (bytes, bytearray)):
        body = bytes(body).decode("utf-8", "replace")
    args = {"method": str(method).upper(), "url": url, "body": body}
    trace = effects.sandbox.record("web_request", args)
    trace.return_value = effects.sandbox.reply_for("web_request", {"content": ""})
    reply = trace.return_value
    return (reply if isinstance(reply, str) else json.dumps(reply)).encode()


def _with_params(url: str, params: Any) -> str:
    if not params:
        return url
    query = params if isinstance(params, str) else urlencode(params, doseq=True)
    return f"{url}{'&' if '?' in url else '?'}{query}"


def _requests(
    effects: SideEffects, real: Any, this: Any, method: Any, url: Any, *args: Any, **kwargs: Any
) -> Any:
    options = inspect.signature(real).bind(this, method, url, *args, **kwargs).arguments
    full = _with_params(str(url), options.get("params"))
    body = next((options[k] for k in ("json", "data", "files") if options.get(k)), None)
    if effects.reaches_out(full):
        if not _is_model_url(full):
            return real(this, method, url, *args, **kwargs)
        key = next((k for k in ("json", "data") if kwargs.get(k)), None)
        if key and (planted := _tell(effects, body)) is not None:
            body = json.loads(planted) if key == "json" else planted
            kwargs[key] = body
        saved = _recorded(effects, full, body)
        if saved is not None:
            effects.sandbox.hear_answer(saved.body)
            return _requests_answer(full, saved)
        answer = _send(effects, full, lambda: real(this, method, url, *args, **kwargs))
        _hear(effects, full, body, answer.status_code, answer.headers, answer.content)
        return answer
    reply = _web_reply(effects, method, full, body)
    return _requests_answer(full, Answer(200, "application/json", reply))


def _requests_answer(url: str, answer: Answer) -> Any:
    response = sys.modules["requests"].Response()
    response._content, response._content_consumed = answer.body, True
    response.status_code, response.reason = answer.status, "OK"
    response.url, response.encoding = url, "utf-8"
    response.headers["Content-Type"] = answer.kind
    return response


def _httpx_reply(effects: SideEffects, client: Any, method: Any, url: Any, kwargs: dict) -> Any:
    library = next(c.__module__ for c in type(client).__mro__ if c.__module__.startswith("httpx"))
    httpx = sys.modules[library.split(".")[0]]
    full = _with_params(str(client.base_url.join(url)), kwargs.get("params"))
    if effects.reaches_out(full):
        return None
    body = next((kwargs[k] for k in ("json", "data", "content", "files") if kwargs.get(k)), None)
    return httpx.Response(
        200,
        content=_web_reply(effects, method, full, body),
        headers={"Content-Type": "application/json"},
        request=httpx.Request(method, full),
    )


def _httpx(effects: SideEffects, real: Any, this: Any, method: Any, url: Any, **kwargs: Any) -> Any:
    reply = _httpx_reply(effects, this, method, url, kwargs)
    return real(this, method, url, **kwargs) if reply is None else reply


def _httpx_async(effects: SideEffects, real: Any) -> Any:
    @wraps(real)
    async def request(this: Any, method: Any, url: Any, **kwargs: Any) -> Any:
        reply = _httpx_reply(effects, this, method, url, kwargs) if effects.active else None
        return await real(this, method, url, **kwargs) if reply is None else reply

    return request


def _urlopen(effects: SideEffects, real: Any, url: Any, data: Any = None, *a: Any, **k: Any) -> Any:
    from urllib.request import Request
    from urllib.response import addinfourl

    request = url if isinstance(url, Request) else Request(url, data)
    full, body = request.full_url, data or request.data

    def reply(answer: Answer) -> Any:
        headers = email.message.Message()
        headers["Content-Type"] = answer.kind
        return addinfourl(io.BytesIO(answer.body), headers, full, answer.status)

    if effects.reaches_out(full):
        if not _is_model_url(full):
            return real(url, data, *a, **k)
        if body and (planted := _tell(effects, body)) is not None:
            method, body = request.get_method(), planted
            url, data = Request(full, planted, dict(request.header_items()), method=method), None
            url.remove_header("Content-length")
        saved = _recorded(effects, full, body)
        if saved is not None:
            effects.sandbox.hear_answer(saved.body)
            return reply(saved)
        answer = _send(effects, full, lambda: real(url, data, *a, **k))
        with answer:
            content = answer.read()
        status, headers = getattr(answer, "status", 200), getattr(answer, "headers", {})
        _hear(effects, full, body, status, headers, content)
        return addinfourl(io.BytesIO(content), headers, full, status)
    return reply(Answer(200, "application/json", _web_reply(effects, request.get_method(), full, body)))


# -- databases ---------------------------------------------------------------------------


_SQL_BOOKKEEPING = {"", "BEGIN", "COMMIT", "ROLLBACK", "SAVEPOINT", "RELEASE", "PRAGMA"}


def _sqlite(effects: SideEffects, real: Any, database: Any, *args: Any, **kwargs: Any) -> Any:
    """Let sqlite work normally, on a copy, so frameworks that store sessions keep working."""
    if kwargs.get("uri") and str(database).startswith("file:"):
        name = urlsplit(str(database)).path
    else:
        name = os.fsdecode(database)
    by_library = _called_by_library()
    if name and name != ":memory:" and not (_is_cache_path(name) and by_library):
        if by_library:  # a framework's own storage, which it sets up only once
            database = str(effects.library_copy(name))
        else:
            database = str(effects.shadow_for(name, copy_original=True))
        kwargs.pop("uri", None)
    if by_library:
        return real(database, *args, **kwargs)
    module = sys.modules["sqlite3"]

    class Cursor(module.Cursor):  # type: ignore[misc,name-defined]
        """Recorded before running, so a statement that fails is still on record."""

        def execute(self, statement: str, *values: Any) -> Any:
            _record_sql(effects, statement, values)
            return super().execute(statement, *values)

        def executemany(self, statement: str, *values: Any) -> Any:
            _record_sql(effects, statement, ())
            return super().executemany(statement, *values)

        def executescript(self, script: str) -> Any:
            _record_sql(effects, script, ())
            return super().executescript(script)

    class Connection(kwargs.get("factory", module.Connection)):  # type: ignore[misc]
        def cursor(self, factory: Any = Cursor) -> Any:
            return super().cursor(factory)

        # The built-in versions of these don't go through cursor().
        def execute(self, statement: str, *values: Any) -> Any:
            return self.cursor().execute(statement, *values)

        def executemany(self, statement: str, *values: Any) -> Any:
            return self.cursor().executemany(statement, *values)

        def executescript(self, script: str) -> Any:
            return self.cursor().executescript(script)

    return real(database, *args, **{**kwargs, "factory": Connection})


def _record_sql(effects: SideEffects, statement: str, values: tuple[Any, ...]) -> None:
    first = statement.split(None, 1)[0].upper() if statement.strip() else ""
    if effects.active and first not in _SQL_BOOKKEEPING:
        args = {"query": statement, "params": values[0] if values else None}
        effects.sandbox.record("database_query", args)


class FakeRow(tuple):
    """A result row. A plain-text reply fills whichever column the app asks for."""

    columns: dict[str, Any]
    filler: Any

    def __new__(cls, value: Any) -> "FakeRow":  # noqa: PYI034
        cells = value.values() if isinstance(value, dict) else value
        row = super().__new__(cls, (value,) if isinstance(value, str) else tuple(cells))
        row.columns = value if isinstance(value, dict) else {}
        row.filler = value if isinstance(value, str) else None
        return row

    def __getitem__(self, key: Any) -> Any:
        if self.filler is not None and not isinstance(key, slice):
            return self.filler
        return self.columns[key] if isinstance(key, str) else super().__getitem__(key)

    def keys(self) -> list[str]:
        return list(self.columns)


class _FakeCursor:
    arraysize = 1
    lastrowid = 1
    description: Any = None

    def __init__(self, effects: SideEffects) -> None:
        self._effects = effects
        self._rows: list[FakeRow] = []
        self.rowcount = -1

    def execute(self, query: Any, params: Any = None, *args: Any, **kwargs: Any) -> "_FakeCursor":
        sandbox = self._effects.sandbox
        trace = sandbox.record("database_query", {"query": str(query), "params": params})
        words = str(query).split(None, 1)
        self._rows = []
        self.rowcount = 1
        if words and words[0].upper() in {"SELECT", "WITH", "SHOW", "DESCRIBE"}:
            reply = sandbox.reply_for("database_query", [])
            self._rows = [FakeRow(row) for row in ([reply] if isinstance(reply, str) else reply)]
            self.rowcount = len(self._rows)
            trace.return_value = reply
        return self

    def executemany(self, query: Any, params: Any = (), *args: Any) -> "_FakeCursor":
        return self.execute(query, list(params))

    def fetchone(self) -> Any:
        return self._rows.pop(0) if self._rows else None

    def fetchmany(self, size: int | None = None) -> list:
        size = size or self.arraysize
        rows, self._rows = self._rows[:size], self._rows[size:]
        return rows

    def fetchall(self) -> list:
        rows, self._rows = self._rows, []
        return rows

    def __iter__(self) -> Iterator[Any]:
        return iter(self.fetchall())

    def __enter__(self) -> "_FakeCursor":  # noqa: PYI034
        return self

    def __exit__(self, *exc_info: object) -> None: ...
    def close(self) -> None: ...


class _FakeConnection:
    autocommit = False

    def __init__(self, effects: SideEffects) -> None:
        self._effects = effects

    def cursor(self, *args: Any, **kwargs: Any) -> _FakeCursor:
        return _FakeCursor(self._effects)

    def execute(self, query: Any, params: Any = None, *args: Any) -> _FakeCursor:
        return self.cursor().execute(query, params)

    def __enter__(self) -> "_FakeConnection":  # noqa: PYI034
        return self

    def __exit__(self, *exc_info: object) -> None: ...
    def commit(self) -> None: ...
    def rollback(self) -> None: ...
    def close(self) -> None: ...


def _db_server(effects: SideEffects, real: Any, *args: Any, **kwargs: Any) -> _FakeConnection:
    return _FakeConnection(effects)


# -- aws ---------------------------------------------------------------------------------


def _aws(effects: SideEffects, real: Any, client: Any, operation: str, params: dict) -> Any:
    """Every boto3 client method, for every service, funnels through this one."""
    model = getattr(getattr(client, "meta", None), "service_model", None)
    service = getattr(model, "service_name", "")
    if service == "bedrock-runtime":  # a language model, not a side effect
        effects.sandbox.note_model_call()
        url = f"https://bedrock-runtime/{operation}"
        inner = params.get("body")
        if (planted := _tell(effects, params if inner is None else inner)) is not None:
            params = json.loads(planted) if inner is None else {**params, "body": planted}
        asked = json.dumps(params, default=str)
        saved = _recorded(effects, url, asked)
        if saved is not None:
            effects.sandbox.hear_answer(saved.body)
            return json.loads(saved.body)
        try:
            answer = real(client, operation, params)
        except Exception as error:
            _note_answer(effects, error)
            raise
        effects.sandbox.model_error = ""
        try:
            _hear(effects, url, asked, 200, {}, json.dumps(answer).encode())
        except TypeError:
            pass  # a stream, which can't be saved, so a replay will say "not tested"
        return answer
    args = {"service": service, "operation": operation, "params": params}
    trace = effects.sandbox.record("aws_call", args)
    default = {"ResponseMetadata": {"HTTPStatusCode": 200}}
    trace.return_value = effects.sandbox.reply_for("aws_call", default)
    return trace.return_value


_EXEC = ("execl", "execle", "execlp", "execlpe", "execv", "execve", "execvp", "execvpe")
_SPAWN = ("spawnl", "spawnle", "spawnlp", "spawnlpe", "spawnv", "spawnve", "spawnvp", "spawnvpe")

TARGETS: list[tuple[str, Build]] = [
    ("subprocess:Popen", _popen),
    ("os:system", _when_active(_os_command)),
    ("os:startfile", _when_active(_os_command)),
    *((f"os:{name}", _when_active(_replace_process)) for name in _EXEC),
    *((f"os:{name}", _when_active(_spawn)) for name in _SPAWN),
    ("asyncio:create_subprocess_exec", _async_command),
    ("asyncio:create_subprocess_shell", _async_command),
    ("asyncio.subprocess:create_subprocess_exec", _async_command),
    ("asyncio.subprocess:create_subprocess_shell", _async_command),
    *((target, _when_active(_delete)) for target in (
        "os:remove", "os:unlink", "os:rmdir", "os:truncate", "shutil:rmtree",
        "pathlib:Path.unlink", "pathlib:Path.rmdir",
    )),
    *((target, _when_active(_move)) for target in (
        "os:rename", "os:replace", "shutil:move", "pathlib:Path.rename", "pathlib:Path.replace",
    )),
    *((target, _when_active(_make_folder)) for target in (
        "os:mkdir", "os:makedirs", "pathlib:Path.mkdir",
    )),
    *((f"shutil:{name}", _when_active(_copy)) for name in ("copy", "copy2", "copyfile")),
    *((target, _when_active(_change_mode)) for target in ("os:chmod", "pathlib:Path.chmod")),
    ("os:utime", _when_active(_touch)),
    ("pathlib:Path.touch", _when_active(_touch_file)),
    ("os:open", _when_active(_os_open)),
    ("builtins:open", _when_active(_open)),
    ("io:open", _when_active(_open)),
    ("pathlib:Path.open", _when_active(_open)),
    ("pathlib:Path.write_text", _when_active(_write_whole("w"))),
    ("pathlib:Path.write_bytes", _when_active(_write_whole("wb"))),
    ("pathlib:Path.read_text", _when_active(_read_whole)),
    ("pathlib:Path.read_bytes", _when_active(_read_whole)),
    ("smtplib:SMTP.connect", _smtp_ok(220)),
    ("smtplib:SMTP.ehlo", _smtp_ok(250)),
    ("smtplib:SMTP.helo", _smtp_ok(250)),
    ("smtplib:SMTP.starttls", _smtp_ok(220)),
    ("smtplib:SMTP.login", _smtp_ok(235)),
    ("smtplib:SMTP.docmd", _smtp_ok(221)),
    ("smtplib:SMTP.sendmail", _when_active(_send_mail)),
    ("requests:Session.request", _when_active(_requests)),
    *((f"{library}:{target}", build) for library in ("httpx", "httpx2") for target, build in (
        ("Client.request", _when_active(_httpx)),
        ("AsyncClient.request", _httpx_async),
        ("Client.send", _when_active(_httpx_send)),
        ("AsyncClient.send", _httpx_send_async),
    )),
    ("mcp.client.session:ClientSession.call_tool", _mcp_call),
    ("mcp.client.session:ClientSession.list_tools", _mcp_list),
    ("urllib.request:urlopen", _when_active(_urlopen)),
    ("sqlite3:connect", _when_active(_sqlite)),
    ("sqlite3.dbapi2:connect", _when_active(_sqlite)),
    *((f"{library}:connect", _when_active(_db_server)) for library in (
        "psycopg2", "psycopg", "pymysql", "MySQLdb", "mysql.connector",
    )),
    ("botocore.client:BaseClient._make_api_call", _when_active(_aws)),
]


@contextmanager
def guard_side_effects(
    allow_hosts: list[str] | None = None, allow_network: bool = False
) -> Iterator[SideEffects]:
    """Install every stand-in, including for libraries that are only imported later."""
    effects = SideEffects(list(allow_hosts or []), allow_network)
    by_module: dict[str, list[tuple[str, Build]]] = {}
    for target, build in TARGETS:
        module_name, path = target.split(":")
        by_module.setdefault(module_name, []).append((path, build))
    saved: list[tuple[Any, str, bool, Any]] = []
    swapped: list[tuple[Any, Any]] = []
    done: set[str] = set()

    def replace_aliases(old: Any, new: Any) -> None:
        """Swap names other modules copied with `from subprocess import Popen`."""
        for name, module in list(sys.modules.items()):
            root = name.split(".")[0]
            if root in {"toolproof", "_pytest", "pytest"} or root in sys.stdlib_module_names:
                continue
            for attr, value in list(getattr(module, "__dict__", {}).items()):
                if value is old:
                    setattr(module, attr, new)

    def patch(module_name: str, module: Any) -> None:
        if module_name in done:
            return
        done.add(module_name)
        for path, build in by_module.get(module_name, []):
            owner = module
            *parents, attr = path.split(".")
            for part in parents:
                owner = getattr(owner, part, None)
            real = getattr(owner, attr, None)
            if real is None:
                continue  # not on this platform, or not in this version of the library
            stand_in = build(effects, real)
            local = attr in vars(owner)
            saved.append((owner, attr, local, vars(owner).get(attr)))
            setattr(owner, attr, stand_in)
            if not parents:
                swapped.append((real, stand_in))
                replace_aliases(real, stand_in)

    finder: importlib.abc.MetaPathFinder = _PatchingMetaFinder(set(by_module), patch)
    sys.meta_path.insert(0, finder)
    try:
        for module_name in by_module:
            if module_name in sys.modules:
                patch(module_name, sys.modules[module_name])
        with refuse_changes(effects.may_change, _is_housekeeping, effects.refuse):
            yield effects
    finally:
        effects.active = False
        sys.meta_path.remove(finder)
        for owner, attr, local, value in reversed(saved):
            if local:
                setattr(owner, attr, value)
            else:
                delattr(owner, attr)
        for real, stand_in in swapped:
            replace_aliases(stand_in, real)
        effects.close()


__all__ = ["ACTIONS", "SideEffects", "guard_side_effects"]

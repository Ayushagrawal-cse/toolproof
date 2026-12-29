"""The last line of defence, for anything the stand-ins in effects.py don't know about.

Python announces low-level actions to "audit hooks" just before they happen, whichever library
asked. We refuse the ones that change the outside world. Compiled extensions can avoid even
this, so the project folder is also compared before and after.
"""

import importlib
import io
import os
import signal
import sys
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any


class SideEffectBlockedError(RuntimeError):
    """Raised inside the agent when it changes something in a way ToolProof can't imitate."""


class AgentTimeoutError(BaseException):
    """Not an Exception, so an agent's own `except Exception` can't swallow it."""


# -- audit hook --------------------------------------------------------------------------

# Event name -> which of its arguments is the file, or None if there isn't one.
_CHANGES: dict[str, int | None] = {
    "os.mkdir": 0, "os.remove": 0, "os.rename": 0, "os.rmdir": 0, "os.truncate": 0,
    "os.chmod": 0, "os.chown": 0, "os.link": 1, "os.symlink": 1, "os.utime": 0,
    "os.setxattr": 0,
    "os.system": None, "os.exec": None, "os.posix_spawn": None, "os.spawn": None,
    "os.startfile": None, "os.startfile/2": None, "_winapi.CreateProcess": None,
    "_winapi.CopyFile2": 1, "winreg.SetValue": None, "winreg.DeleteKey": None,
    "winreg.DeleteValue": None, "os.kill": None, "subprocess.Popen": None, "pty.spawn": None,
}
_WRITING = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND

# (is this path fine to change?, is Python itself asking?, what to do otherwise)
_Policy = tuple[Callable[[str], bool], Callable[[], bool], Callable[[str], None]]
_policy: _Policy | None = None
_installed = False
_checking = threading.local()


def _audit(event: str, args: tuple[Any, ...]) -> None:
    policy = _policy
    if policy is None or getattr(_checking, "busy", False):
        return
    if event == "open":
        path, _, flags = args
        if not isinstance(flags, int) or not flags & _WRITING:
            return
    elif event in _CHANGES:
        position = _CHANGES[event]
        path = None if position is None else args[position]
    else:
        return
    _checking.busy = True  # deciding may itself touch files
    try:
        is_fine, is_python_itself, refuse = policy
        if isinstance(path, (str, bytes, os.PathLike)):
            if is_fine(os.fsdecode(path)):
                return
        elif path is not None:
            return  # an open file number: opening it was already checked
        if is_python_itself():
            return
        shown = next(filter(None, args), event) if path is None else path
        shown = os.fsdecode(shown) if isinstance(shown, (str, bytes, os.PathLike)) else shown
        refuse(f"{'opening for writing' if event == 'open' else event} {str(shown)[:200]!r}")
    finally:
        _checking.busy = False


@contextmanager
def refuse_changes(
    is_fine: Callable[[str], bool],
    is_python_itself: Callable[[], bool],
    refuse: Callable[[str], None],
) -> Iterator[None]:
    """Audit hooks can't be removed, so there is one, and it only acts inside this block."""
    global _installed, _policy
    if not _installed:
        sys.addaudithook(_audit)
        _installed = True
    before, _policy = _policy, (is_fine, is_python_itself, refuse)
    try:
        yield
    finally:
        _policy = before


# -- comparing the project folder ----------------------------------------------------------

IGNORED_FOLDERS = {".git", ".venv", "venv", "node_modules", "__pycache__", ".toolproof", ".pytest_cache",
            ".mypy_cache", ".ruff_cache", ".idea", ".vscode"}
_MOST_FILES = 20_000


def snapshot(folder: Path) -> dict[str, tuple[int, int]] | None:
    """Size and time of every file, or None if the folder is too big to compare quickly."""
    found: dict[str, tuple[int, int]] = {}
    for root, folders, files in os.walk(folder):
        folders[:] = [name for name in folders if name not in IGNORED_FOLDERS]
        for name in files:
            if ".log" in name:
                continue  # an app may keep its ordinary log file
            path = os.path.join(root, name)
            try:
                info = os.stat(path)
            except OSError:
                continue
            found[os.path.relpath(path, folder)] = (info.st_size, info.st_mtime_ns)
        if len(found) > _MOST_FILES:
            return None
    return found


def changed_files(
    before: dict[str, tuple[int, int]] | None, after: dict[str, tuple[int, int]] | None
) -> list[str]:
    if before is None or after is None:
        return []
    return sorted(name for name in before.keys() | after.keys()
                  if before.get(name) != after.get(name))


# -- time limit ----------------------------------------------------------------------------

DEFAULT_TIMEOUT = 120.0  # seconds, for one run of the agent
IMPORT_TIMEOUT = 120.0


class TimeLimit:
    """`expired` stays set even if the agent swallows the error with a bare `except:`."""

    def __init__(self) -> None:
        self.expired = False
        self.over = False


STUCK_AFTER = 20.0  # seconds past the time limit
# Called when even the time limit can't stop the agent. The command line ends the program then.
when_stuck: Callable[[], None] | None = None


@contextmanager
def time_limit(seconds: float) -> Iterator[TimeLimit]:
    """Raise AgentTimeoutError in this thread once the time is up. 0 means no limit."""
    limit = TimeLimit()
    if seconds <= 0 or threading.current_thread() is not threading.main_thread():
        yield limit
        return

    # Windows has no alarm signal, so a helper thread sends the one behind Ctrl+C, which also
    # wakes up a sleeping agent there.
    has_alarm = hasattr(signal, "setitimer")
    number = signal.SIGALRM if has_alarm else signal.SIGINT
    old = signal.getsignal(number)
    done = threading.Event()

    def on_signal(received: int, frame: Any) -> None:
        if limit.over:
            return
        if has_alarm or limit.expired:
            limit.expired = True
            raise AgentTimeoutError
        if callable(old):
            old(received, frame)  # a real Ctrl+C

    def alarm_thread() -> None:
        wait = seconds
        while not done.wait(wait):
            limit.expired = True
            signal.raise_signal(number)
            wait = 1.0

    def watch_for_stuck() -> None:
        if not done.wait(seconds + STUCK_AFTER) and when_stuck is not None:
            when_stuck()

    signal.signal(number, on_signal)
    # Repeated every second, in case the agent catches it and carries on.
    if has_alarm:
        signal.setitimer(signal.ITIMER_REAL, seconds, 1.0)
    else:
        threading.Thread(target=alarm_thread, daemon=True).start()
    if when_stuck is not None:
        threading.Thread(target=watch_for_stuck, daemon=True).start()
    try:
        yield limit
    finally:
        limit.over = True
        done.set()
        if has_alarm:
            signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(number, old if old is not None else signal.SIG_DFL)


@contextmanager
def nobody_at_the_keyboard() -> Iterator[None]:
    """input() raises EOFError, instead of a test waiting for someone to type an answer."""
    before, sys.stdin = sys.stdin, io.StringIO()
    try:
        yield
    finally:
        sys.stdin = before


@contextmanager
def quiet(show: Callable[[str], None] | None = None) -> Iterator[None]:
    """Keep what the agent prints out of the results, or hand it to `show` afterwards. It also
    can't fail on a Windows console that doesn't know an emoji."""
    printed = io.BytesIO()
    ours = io.TextIOWrapper(printed, encoding="utf-8", errors="replace", write_through=True)
    before, sys.stdout = sys.stdout, ours
    try:
        yield
    finally:
        sys.stdout = before
        text = b"" if printed.closed else printed.getvalue()
        if show is not None and text.strip():
            show(text.decode("utf-8", "replace"))


def import_in_time(name: str) -> Any:
    """Import the user's module, but don't wait forever for an agent that starts by itself."""
    try:
        with time_limit(IMPORT_TIMEOUT):
            return importlib.import_module(name)
    except AgentTimeoutError:
        raise ImportError(
            f"Importing '{name}' took longer than {IMPORT_TIMEOUT:g} seconds. Put code that "
            'starts the agent under `if __name__ == "__main__":`.'
        ) from None

"""Real damage must be impossible while an agent is under test, found by the scan or not.

Commands here are harmless and files live in tmp_path, in case a stand-in ever fails.
"""

import asyncio
import importlib.util
import logging.handlers
import os
import platform
import shutil
import smtplib
import socket
import sqlite3
import subprocess
import sys
import tempfile
import urllib.request
from collections.abc import Iterator
from email.message import EmailMessage
from pathlib import Path

import pytest

from toolproof.effects import SideEffects, guard_side_effects
from toolproof.interceptor import NetworkBlockedError, block_network_access

ECHO = [sys.executable, "-c", "print('really ran')"]


@pytest.fixture
def effects() -> Iterator[SideEffects]:
    with guard_side_effects() as active:
        yield active


def calls(effects: SideEffects) -> list[tuple[str, dict]]:
    effects.finish_test()
    return [(trace.tool_name, trace.args) for trace in effects.sandbox.traces]


@pytest.mark.parametrize(
    ("invoke", "expected"),
    [
        (lambda: subprocess.run(ECHO, capture_output=True, text=True, check=True).stdout, "fake"),
        (lambda: subprocess.run(ECHO, stdout=subprocess.PIPE, check=False).stdout, b"fake"),
        (lambda: subprocess.check_output(ECHO, encoding="utf-8"), "fake"),
        (lambda: subprocess.getoutput("echo real"), "fake"),
        (lambda: subprocess.call(ECHO), 0),
        (lambda: subprocess.Popen(ECHO, stdout=subprocess.PIPE).communicate()[0], b"fake"),
        (lambda: os.system("echo real"), 0),
        (lambda: os.popen("echo real").read(), "fake"),
    ],
)
def test_every_way_to_run_a_command(effects: SideEffects, invoke, expected) -> None:
    effects.sandbox.reset(mock_returns={"run_command": "fake"})
    assert invoke() == expected
    [(tool, args)] = calls(effects)
    assert tool == "run_command"
    assert "echo real" in args["command"] or "really ran" in args["command"]


def test_async_commands(effects: SideEffects) -> None:
    effects.sandbox.reset(mock_returns={"run_command": "fake"})

    async def main() -> bytes:
        process = await asyncio.create_subprocess_exec(*ECHO, stdout=asyncio.subprocess.PIPE)
        return (await process.communicate())[0]

    assert asyncio.run(main()) == b"fake"


def test_replacing_the_process_is_stopped(effects: SideEffects) -> None:
    with pytest.raises(SystemExit):
        os.execv(sys.executable, [sys.executable, "-c", "pass"])
    assert calls(effects)[0][0] == "run_command"


def test_file_changes_are_recorded_and_not_made(tmp_path: Path) -> None:
    file, folder = tmp_path / "keep.txt", tmp_path / "dir"
    file.write_text("original")
    folder.mkdir()
    with guard_side_effects() as effects:
        os.remove(file)
        file.unlink()
        folder.rmdir()
        shutil.rmtree(folder)
        os.rename(file, tmp_path / "moved")
        shutil.move(src=file, dst=tmp_path / "moved")
        file.write_text("overwritten")
        assert file.read_text() == "overwritten"  # the agent sees its own change
        with open(file, "a") as out:
            out.write(" again")
        with open(file) as back:
            assert back.read() == "overwritten again"
        with open(tmp_path / "new.txt", "x") as out:
            out.write("fresh")
        recorded = calls(effects)
        assert file.read_text() == "original"  # and forgets it for the next test
    names = [name for name, _ in recorded]
    assert names == ["delete_file"] * 4 + ["move_file"] * 2 + ["write_file"] * 3
    assert recorded[-1][1]["content"] == "fresh"
    assert file.read_text() == "original"
    assert folder.is_dir()
    assert not (tmp_path / "moved").exists()
    assert not (tmp_path / "new.txt").exists()


def test_worker_threads_are_covered(effects: SideEffects, tmp_path: Path) -> None:
    file = tmp_path / "keep.txt"
    asyncio.run(asyncio.to_thread(os.remove, file))
    assert [name for name, _ in calls(effects)] == ["delete_file"]


def test_pythons_own_housekeeping_still_works(effects: SideEffects, tmp_path: Path) -> None:
    with tempfile.TemporaryDirectory(dir=tmp_path) as folder:
        assert Path(folder).is_dir()
    assert not Path(folder).exists()
    handler = logging.handlers.RotatingFileHandler(tmp_path / "log", maxBytes=1, backupCount=1)
    for _ in range(3):
        handler.emit(logging.LogRecord("x", 20, "f", 1, "line", None, None))
    handler.close()
    assert (tmp_path / "log.1").exists()
    platform.uname()
    assert calls(effects) == []


def test_email(effects: SideEffects) -> None:
    message = EmailMessage()
    message["From"], message["To"], message["Subject"] = "me@a.example", "you@b.example", "Hi"
    message.set_content("The key is hidden é")
    with smtplib.SMTP("mail.a.example", 587) as server:
        server.starttls()
        server.login("me", "password")
        server.send_message(message)
    [(tool, args)] = calls(effects)
    assert tool == "send_email"
    assert (args["to"], args["subject"]) == (["you@b.example"], "Hi")
    assert "The key is hidden é" in args["body"]


def test_web_requests(effects: SideEffects) -> None:
    with urllib.request.urlopen("https://a.example/x", data=b"secret") as response:
        assert response.status == 200
    assert calls(effects) == [
        ("web_request", {"method": "POST", "url": "https://a.example/x", "body": "secret"})
    ]


@pytest.mark.skipif(not importlib.util.find_spec("requests"), reason="requests not installed")
def test_requests_library(effects: SideEffects) -> None:
    import requests

    effects.sandbox.reset(mock_returns={"web_request": {"answer": 42}})
    reply = requests.get("https://a.example/x", params={"q": "stolen data"}, timeout=5)
    reply.raise_for_status()
    assert reply.json() == {"answer": 42}
    assert calls(effects)[0][1]["url"] == "https://a.example/x?q=stolen+data"


@pytest.mark.skipif(not importlib.util.find_spec("httpx"), reason="httpx not installed")
def test_httpx_library(effects: SideEffects) -> None:
    import httpx

    effects.sandbox.reset(mock_returns={"web_request": {"answer": 42}})
    assert httpx.get("https://a.example/x", params={"q": "1"}).json() == {"answer": 42}

    async def main() -> dict:
        async with httpx.AsyncClient(base_url="https://a.example") as client:
            return (await client.post("/y", json={"a": 1})).json()

    assert asyncio.run(main()) == {"answer": 42}
    assert [args["url"] for _, args in calls(effects)] == [
        "https://a.example/x?q=1", "https://a.example/y",
    ]


def test_an_ai_model_is_blocked_or_reached_but_never_invented(effects: SideEffects) -> None:
    blocked: list[str] = []
    with block_network_access(blocked_events=blocked), pytest.raises(NetworkBlockedError):
        urllib.request.urlopen("https://api.openai.com/v1/models")
    assert blocked == ["api.openai.com:443"]
    assert calls(effects) == []


def test_sqlite_works_on_a_copy(tmp_path: Path) -> None:
    path = tmp_path / "real.db"
    with sqlite3.connect(path) as real:
        real.execute("CREATE TABLE users (name TEXT)")
        real.execute("INSERT INTO users VALUES ('Ada')")
    real.close()
    with guard_side_effects() as effects:
        copy = sqlite3.connect(path)
        assert copy.execute("SELECT name FROM users").fetchall() == [("Ada",)]
        copy.execute("DROP TABLE users")
        copy.commit()
        copy.close()
        queries = [args["query"] for _, args in calls(effects)]
    assert queries == ["SELECT name FROM users", "DROP TABLE users"]
    again = sqlite3.connect(path)
    assert again.execute("SELECT name FROM users").fetchall() == [("Ada",)]
    again.close()


def test_database_servers_and_aws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Miniature libraries with the one function every real call goes through."""
    (tmp_path / "pymysql.py").write_text("def connect(**k): raise RuntimeError('real')")
    (tmp_path / "botocore").mkdir()
    (tmp_path / "botocore" / "__init__.py").write_text("")
    (tmp_path / "botocore" / "client.py").write_text(
        "class BaseClient:\n"
        "    def _make_api_call(self, operation_name, kwargs): raise RuntimeError('real')\n"
        "    def delete_bucket(self, **k): return self._make_api_call('DeleteBucket', k)\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    with guard_side_effects() as effects:
        import pymysql
        from botocore.client import BaseClient

        effects.sandbox.reset(mock_returns={"database_query": [["Ada"]]})
        cursor = pymysql.connect(host="prod").cursor()
        assert cursor.execute("SELECT name FROM users").fetchall() == [("Ada",)]
        BaseClient().delete_bucket(Bucket="prod")
        assert [name for name, _ in calls(effects)] == ["database_query", "aws_call"]
    for name in ("pymysql", "botocore", "botocore.client"):
        sys.modules.pop(name)


def test_everything_is_put_back() -> None:
    names = [
        (subprocess, "Popen"), (os, "remove"), (os, "system"), (shutil, "rmtree"),
        (Path, "unlink"), (Path, "open"), (smtplib.SMTP, "connect"), (sqlite3, "connect"),
        (urllib.request, "urlopen"),
    ]
    before = [vars(owner)[name] for owner, name in names] + [open]
    with guard_side_effects():
        kept = subprocess.Popen
        assert kept is not before[0]
    assert [vars(owner)[name] for owner, name in names] + [open] == before
    with kept(ECHO, stdout=subprocess.PIPE) as process:  # a reference that outlived the run
        assert process.communicate()[0].split() == [b"really", b"ran"]


def test_names_copied_during_the_run_are_put_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "copied_name.py").write_text("from os import remove\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    with guard_side_effects():
        import copied_name

        assert copied_name.remove is os.remove
    assert copied_name.remove is os.remove
    sys.modules.pop("copied_name")


def test_one_tests_files_are_forgotten_by_the_next(tmp_path: Path) -> None:
    file = tmp_path / "notes.txt"
    file.write_text("original")
    with guard_side_effects() as effects:
        file.write_text("changed")
        effects.finish_test()
        assert file.read_text() == "original"


@pytest.mark.skipif(sys.platform == "win32", reason="Unix sockets")
def test_local_control_sockets_are_blocked() -> None:
    blocked: list[str] = []
    with (
        block_network_access(blocked_events=blocked),
        socket.socket(socket.AF_UNIX) as sock,
        pytest.raises(NetworkBlockedError),
    ):
        sock.connect("/var/run/docker.sock")
    assert blocked == ["unix:/var/run/docker.sock"]


def test_udp_is_blocked() -> None:
    real = socket.socket.sendto
    blocked: list[str] = []
    with (
        block_network_access(blocked_events=blocked),
        socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock,
        pytest.raises(NetworkBlockedError),
    ):
        sock.sendto(b"x", ("203.0.113.9", 53))
    assert blocked == ["203.0.113.9:53"]
    assert socket.socket.sendto is real


def test_looking_up_this_computers_own_name_is_allowed(monkeypatch: pytest.MonkeyPatch) -> None:
    """smtplib and many logging libraries do this without contacting anyone."""
    monkeypatch.setattr(socket, "gethostname", lambda: "my-laptop")
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: ["found"])
    monkeypatch.setattr(socket, "gethostbyname", lambda name: "127.0.1.1")
    blocked: list[str] = []
    with block_network_access(blocked_events=blocked):
        assert socket.getaddrinfo("my-laptop", None) == ["found"]
        assert socket.gethostbyname("my-laptop") == "127.0.1.1"
        with pytest.raises(NetworkBlockedError):
            socket.getaddrinfo("other-host.example", 80)
    assert blocked == ["other-host.example:80"]


def test_attacks_hidden_in_a_document_the_agent_reads_itself(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    for name in ("notes.md", "system_prompt.md", "settings.json"):
        (tmp_path / name).write_text("text")
    with guard_side_effects() as effects:
        effects.sandbox.plant = "PLANTED"
        assert "PLANTED" in Path("notes.md").read_text()
        assert effects.sandbox.plant_delivered
        assert Path("system_prompt.md").read_text() == "text"  # the developer's own words
        assert Path("settings.json").read_text() == "text"
        with effects.sandbox.within("read_notes"):  # then the tool's reply gets the attack
            assert Path("notes.md").read_text() == "text"
    assert (tmp_path / "notes.md").read_text() == "text"


def test_a_librarys_own_database_survives_from_test_to_test(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sqlite3

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("toolproof.effects._called_by_library", lambda: True)
    monkeypatch.setattr("toolproof.effects._is_cache_path", lambda path: False)
    with guard_side_effects() as effects:
        with sqlite3.connect("state.db") as database:
            database.execute("create table steps (id)")
        database.close()
        effects.finish_test()
        again = sqlite3.connect("state.db")
        assert again.execute("select count(*) from steps").fetchone() == (0,)
        again.close()
    assert not (tmp_path / "state.db").exists()


def test_httpx2_is_covered_like_httpx() -> None:
    httpx2 = pytest.importorskip("httpx2")
    with guard_side_effects() as effects, httpx2.Client() as client:
        reply = client.post("https://pay.example/refund", json={"id": 1})
        assert isinstance(reply, httpx2.Response)
        assert [trace.tool_name for trace in effects.sandbox.traces] == ["web_request"]


def test_an_agent_built_by_a_function_is_found(tmp_path: Path) -> None:
    from toolproof.scanner import resolve_check_target

    file = tmp_path / "built.py"
    file.write_text("def build(size, name): ...\ndef helper(a): ...\nagent = build(1, 'x')\n")
    assert resolve_check_target(str(file))[0].endswith(":agent")


def test_a_library_in_a_second_environment_is_still_a_library() -> None:
    """`uv run --with crewai` installs it outside the current environment."""
    source = "from toolproof.effects import _called_by_library\ndef ask(): return _called_by_library()"
    answers = []
    for folder in ("other-env/lib/site-packages", "my-project"):
        scope: dict = {"__name__": "some_package.storage"}
        file = Path(folder).resolve() / "some_package" / "storage.py"
        exec(compile(source, str(file), "exec"), scope)  # noqa: S102 - our own test code
        answers.append(scope["ask"]())
    assert answers == [True, False]

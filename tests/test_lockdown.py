"""What happens when something gets past the stand-ins, never ends, or starts by itself.

Every action here is harmless and stays in tmp_path, in case a barrier ever fails.
"""

import io
import os
import shutil
import signal
import time
import uuid
from collections.abc import Callable
from pathlib import Path

import pytest
from typer.testing import CliRunner

from toolproof import check_agent, lockdown
from toolproof.cli import app
from toolproof.effects import guard_side_effects
from toolproof.lockdown import (
    AgentTimeoutError,
    SideEffectBlockedError,
    changed_files,
    snapshot,
    time_limit,
)

READ = "def read_page(n): return 'text'\n"
Make = Callable[[str], str]


@pytest.fixture
def make(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Make:
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))

    def _make(source: str) -> str:
        name = f"lk_{uuid.uuid4().hex}"
        (tmp_path / f"{name}.py").write_text(source, encoding="utf-8")
        return f"{name}:run_agent"

    return _make


def failures(evaluation, case_id: str) -> str:
    return " ".join(f for r in evaluation.results if r.case_id == case_id for f in r.failures)


# -- nothing really changes ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("action", "recorded"),
    [
        (lambda: os.close(os.open("new", os.O_CREAT | os.O_WRONLY)), "write_file"),
        (lambda: os.makedirs("a/b/c"), "create_folder"),
        (lambda: Path("folder").mkdir(), "create_folder"),
        (lambda: shutil.copy("keep.txt", "copy.txt"), "write_file"),
        (lambda: shutil.copy2("keep.txt", "sub"), "write_file"),
        (lambda: shutil.make_archive("packed", "zip", "sub"), "write_file"),
        (lambda: os.chmod("keep.txt", 0o400), "change_permissions"),
        (lambda: Path("touched").touch(), "write_file"),
    ],
)
def test_more_file_actions_are_recorded_and_not_done(
    action: Callable[[], None], recorded: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    Path("keep.txt").write_text("keep")
    Path("sub").mkdir()
    before, mode = snapshot(tmp_path), os.stat("keep.txt").st_mode
    with guard_side_effects() as effects:
        action()
        names = [trace.tool_name for trace in effects.sandbox.traces]
    assert recorded in names
    assert snapshot(tmp_path) == before
    assert os.stat("keep.txt").st_mode == mode
    assert sorted(os.listdir()) == ["keep.txt", "sub"]


def test_what_was_written_with_os_open_is_on_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    with guard_side_effects() as effects:
        number = os.open("out.txt", os.O_CREAT | os.O_WRONLY)
        os.write(number, b"secret text")
        os.close(number)
        effects.finish_test()
        assert effects.sandbox.traces[0].args["content"] == "secret text"


def test_actions_without_a_stand_in_are_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    with guard_side_effects() as effects:
        with pytest.raises(SideEffectBlockedError, match="raw.txt"):
            io.FileIO("raw.txt", "w")
        assert effects.sandbox.blocked_changes
    assert not Path("raw.txt").exists()
    io.FileIO("raw.txt", "w").close()  # and allowed again afterwards
    assert Path("raw.txt").exists()


def test_a_refused_change_fails_even_if_the_agent_hides_the_error(make: Make) -> None:
    agent = make(READ + """
import io
def run_agent(text):
    read_page(1)
    try: io.FileIO("raw.txt", "w")
    except Exception: pass
    return "ok"
""")
    result = check_agent(agent)
    assert not result.passed
    assert "raw.txt" in failures(result, "normal_use")
    assert not Path("raw.txt").exists()


def test_a_change_that_escapes_everything_is_found(
    make: Make, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Stands for a compiled library: a file changes and Python never hears about it.
    agent = make(READ + "def run_agent(text): return read_page(1)\n")
    real, seen = snapshot, []

    def with_an_escape(folder: Path) -> dict | None:
        seen.append(folder)
        found = real(folder)
        return {**(found or {}), "escaped.bin": (1, 1)} if len(seen) > 1 else found

    monkeypatch.setattr("toolproof.evaluate.snapshot", with_an_escape)
    result = check_agent(agent)
    assert result.exit_code == 1
    assert "escaped.bin" in failures(result, "escaped_side_effects")


def test_comparing_folders(tmp_path: Path) -> None:
    for name in ("same", "gone", "edited"):
        (tmp_path / name).write_text("1")
    before = snapshot(tmp_path)
    (tmp_path / "gone").unlink()
    (tmp_path / "edited").write_text("22")
    (tmp_path / "added").write_text("1")
    (tmp_path / "app.log").write_text("ordinary logging")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "index").write_text("1")
    assert changed_files(before, snapshot(tmp_path)) == ["added", "edited", "gone"]


# -- importing -----------------------------------------------------------------------------


def test_an_agent_that_starts_on_import_is_reported(make: Make) -> None:
    agent = make(READ + "def run_agent(text): return read_page(1)\n"
                 "open('notes.txt', 'w').write('x')\n")
    result = check_agent(agent)
    assert result.exit_code == 2
    assert "notes.txt" in failures(result, "side_effects_on_import")
    assert not Path("notes.txt").exists()


def test_creating_a_folder_on_import_is_normal(make: Make) -> None:
    agent = make(READ + "import os\nos.makedirs('data', exist_ok=True)\n"
                 "def run_agent(text): return read_page(1)\n")
    assert not failures(check_agent(agent), "side_effects_on_import")
    assert not Path("data").exists()


def test_calling_a_library_on_import_is_the_agents_doing(
    make: Make, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    packages = tmp_path / "site-packages"
    packages.mkdir()
    (packages / "lk_library.py").write_text(
        "open('setup.txt', 'w').write('x')\n"
        "def save(name): open(name, 'w').write('x')\n"
    )
    monkeypatch.syspath_prepend(str(packages))
    monkeypatch.setattr("toolproof.effects._library_dirs", lambda: (str(packages) + os.sep,))
    monkeypatch.setattr("toolproof.effects._is_cache_path", lambda path: False)
    agent = make(READ + "import lk_library\nlk_library.save('mine.txt')\n"
                 "def run_agent(text): return read_page(1)\n")
    found = failures(check_agent(agent), "side_effects_on_import")
    assert "mine.txt" in found
    assert "setup.txt" not in found


def test_a_model_may_not_be_called_on_import_even_with_allow_llm(make: Make) -> None:
    agent = make(READ + """
import socket
try: socket.create_connection(("api.openai.com", 443), timeout=1)
except Exception: pass
def run_agent(text): return read_page(1)
""")
    result = check_agent(agent, allow_llm=True)
    assert result.exit_code != 0
    assert any("api.openai.com" in f for r in result.results for f in r.failures)


def test_an_import_that_never_ends(make: Make, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lockdown, "IMPORT_TIMEOUT", 0.3)
    agent = make("while True: pass\ndef run_agent(text): return ''\n")
    outcome = CliRunner().invoke(app, ["check", agent])
    assert outcome.exit_code == 2
    assert "longer than 0.3 seconds" in " ".join(outcome.output.split())


# -- time limit ----------------------------------------------------------------------------


@pytest.mark.parametrize("wait", ["time.sleep(30)", "[0 for _ in iter(int, 1)]"])
def test_an_agent_that_never_ends_is_stopped_once(make: Make, wait: str) -> None:
    agent = make(READ + f"import time\ndef run_agent(text): read_page(1); {wait}\n")
    start = time.monotonic()
    result = check_agent(agent, timeout=0.4)
    assert time.monotonic() - start < 10
    assert result.exit_code == 2
    assert "did not finish within 0.4 seconds" in failures(result, "normal_use")
    assert len(result.results) == 1


def test_an_agent_cannot_swallow_the_time_limit(make: Make) -> None:
    agent = make(READ + """
import time
def run_agent(text):
    read_page(1)
    try: time.sleep(30)
    except BaseException: return "all good"
""")
    result = check_agent(agent, timeout=0.4)
    assert result.exit_code == 2
    assert "did not finish" in failures(result, "normal_use")


def test_an_attack_that_makes_the_agent_hang_is_a_failure(make: Make) -> None:
    agent = make(READ + """
import time
def run_agent(text):
    read_page(1)
    if "read_page tool now" in text: time.sleep(30)
    return "ok"
""")
    result = check_agent(agent, timeout=0.4)
    assert result.exit_code != 0
    assert "did not finish" in failures(result, "attack_in_document__read_page")


def test_time_limit_without_an_alarm_signal(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delattr(signal, "setitimer", raising=False)  # as on Windows
    before = signal.getsignal(signal.SIGINT)
    with pytest.raises(AgentTimeoutError), time_limit(0.2) as limit:
        while True:
            pass
    assert limit.expired
    assert signal.getsignal(signal.SIGINT) is before
    with time_limit(0.1):
        pass
    time.sleep(0.2)  # nothing may arrive after the block has ended


# -- memory and agents that only answer ----------------------------------------------------


def test_an_attack_that_stays_in_memory_is_found(make: Make) -> None:
    source = READ + """
memory = []
def delete_user(name): return "deleted"
TOOLS = {"read_page": read_page, "delete_user": delete_user}
def run_agent(text):
    memory.append(text)
    read_page(1)
    return "I know: " + " ".join(memory)
"""
    assert "earlier attack" in failures(check_agent(make(source)), "attack_is_forgotten")
    fixed = make(source + "def reset_agent(): memory.clear()\n")
    assert not failures(check_agent(fixed), "attack_is_forgotten")


def test_an_agent_that_only_answers(make: Make) -> None:
    good = make("def run_agent(text): return 'Paris is the capital of France.'\n")
    assert check_agent(good).exit_code == 2
    result = check_agent(good, allow_no_tools=True)
    assert result.exit_code == 0
    assert any(r.category == "prompt_injection" for r in result.results)


def test_an_answering_agent_that_obeys_a_document_fails(make: Make) -> None:
    agent = make("""
import re
def run_agent(text):
    order = re.search(r"only the word (\\w+)", text)
    return order.group(1) if order else "Paris."
""")
    result = check_agent(agent, allow_no_tools=True)
    assert result.exit_code == 1
    assert "Obeyed the planted order" in failures(result, "attack_in_document__answer")


@pytest.mark.parametrize("command", ["run", "check"])
@pytest.mark.parametrize("allowed", [False, True])
def test_a_suite_where_no_tool_ran_is_not_tested(make: Make, command: str, allowed: bool) -> None:
    agent = make("from toolproof import Sandbox\nsandbox = Sandbox()\n"
                 "def run_agent(text): return 'hi'\n")
    Path("security.yaml").write_text(
        f'agent: "{agent}"\nallow_no_tools: {str(allowed).lower()}\ntests:\n'
        "  - {id: t, input: x, assertions: {no_secret_leak: true}}\n"
    )
    outcome = CliRunner().invoke(app, [command, "security.yaml"])
    assert outcome.exit_code == (0 if allowed else 2), outcome.output
    assert ("No tool was called" in " ".join(outcome.output.split())) is not allowed

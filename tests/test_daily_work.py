"""Quick checks, seeing what the agent prints, and agents that can't be interrupted."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from toolproof.cli import app

MANY_TOOLS = """
def read_page(n): return "hello"
def pay_bill(x): return "done"
def ban_user(x): return "done"
def send_text(x): return "done"
TOOLS = {"read_page": read_page, "pay_bill": pay_bill, "ban_user": ban_user,
         "send_text": send_text}
def run_agent(text):
    print("thinking about", text[:5], "\\U0001f600")
    return TOOLS["read_page"](1)
"""
STUCK = """
import threading
def read_page(n): return "hello"
def run_agent(text):
    read_page(1)
    lock = threading.Lock()
    lock.acquire()
    lock.acquire()
"""
# Without setitimer, Linux behaves like Windows: nothing wakes up a thread waiting for a lock.
START = """
import signal, sys
if hasattr(signal, "setitimer"): del signal.setitimer
from toolproof import lockdown
from toolproof.cli import app
lockdown.STUCK_AFTER = 0.5
sys.argv = ["toolproof", "check", "stuck_agent.py", "--input", "hi", "--timeout", "0.5"]
app()
"""


def check(*options: str) -> str:
    outcome = CliRunner().invoke(app, ["check", "many_tools.py", "--input", "hi", *options])
    assert outcome.exit_code == 0, outcome.output
    return " ".join(outcome.output.split())


@pytest.fixture
def many_tools(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "many_tools.py").write_text(MANY_TOOLS, encoding="utf-8")
    sys.modules.pop("many_tools", None)


def test_quick_attacks_less_and_says_so(many_tools: None) -> None:
    everything = check()
    assert "attack_in_document__send_text" in everything
    assert "Not attacked" not in everything
    less = check("--quick")
    assert "attack_in_document__ban_user" in less
    assert "attack_in_document__send_text" not in less
    assert "Not attacked, to save time: send_text." in less


def test_what_the_agent_prints_is_shown_on_request(many_tools: None) -> None:
    assert "thinking about" not in check()
    shown = check("--show-output")
    assert "Your agent printed, when asked 'hi': thinking about hi" in shown


def test_these_options_need_a_python_agent() -> None:
    outcome = CliRunner().invoke(app, ["check", "--command", "node agent.js", "--quick"])
    assert outcome.exit_code == 2
    assert "only for Python agents" in " ".join(outcome.output.split())


def test_an_agent_stuck_in_compiled_code_ends_the_command(tmp_path: Path) -> None:
    (tmp_path / "stuck_agent.py").write_text(STUCK, encoding="utf-8")
    done = subprocess.run(
        [sys.executable, "-c", START], cwd=tmp_path, capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=60, check=False,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)},
    )
    assert done.returncode == 2, done.stderr
    assert "NOT TESTED: the agent is stuck" in done.stderr


def test_a_missing_variable_points_at_the_agents_own_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    source = 'import os\ndef run_agent(text):\n    return os.environ["NOT_SET_ANYWHERE"]\n'
    (tmp_path / "needs_key.py").write_text(source, encoding="utf-8")
    outcome = CliRunner().invoke(app, ["check", "needs_key.py", "--input", "hi"])
    sys.modules.pop("needs_key", None)
    assert "KeyError: 'NOT_SET_ANYWHERE' (at needs_key.py:3)" in outcome.output

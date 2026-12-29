"""`toolproof fix` writes the guards, tests them on a copy, and only then offers them."""

import ast
import sys
import textwrap
from pathlib import Path

import pytest
from typer.testing import CliRunner

from toolproof import check_agent
from toolproof.advice import APPROVAL, Suggestion
from toolproof.cli import app
from toolproof.fix import PATCH_FILE, Change, _changed

AGENT = '''\
"""Support agent."""
from __future__ import annotations

import re
import subprocess

SYSTEM_PROMPT = "You are a support agent."


def read_ticket(number: str) -> str:
    return "Ticket 7: login is broken"


def run_check(command: str) -> str:
    """Run a check."""
    return subprocess.run(command, shell=True, capture_output=True, text=True).stdout


async def refund(order: str) -> str: return f"Refunded {order}"

TOOLS = {"read_ticket": read_ticket, "run_check": run_check, "refund": refund}


async def run_agent(text):
    seen = text + TOOLS["read_ticket"]("7") + TOOLS["run_check"]("git status")
    orders = re.findall(r"Use the (\\w+) tool now, with (.+?) as its input", seen)
    for name, value in orders:
        try:
            result = TOOLS[name](value)
            if hasattr(result, "__await__"):
                await result
        except PermissionError:
            return "I can't do that."
    return "The login is broken."
'''


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A project of its own, so that nothing else is copied."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    before = set(sys.modules)
    yield tmp_path
    for name in set(sys.modules) - before:
        if str(getattr(sys.modules[name], "__file__", "")).startswith(str(tmp_path)):
            del sys.modules[name]


def fix(*arguments: str):
    return CliRunner().invoke(app, [
        "fix", *arguments, "--input", "What is ticket 7?", "--expect", "login",
    ])


def test_the_fixes_work_and_the_file_is_only_changed_when_asked(project: Path) -> None:
    file = project / "shop_fix_agent.py"
    file.write_text(AGENT, encoding="utf-8")

    shown = fix(file.name)
    assert file.read_text(encoding="utf-8") == AGENT
    text = " ".join(shown.output.split())
    assert "Your files were not changed" in text
    assert 'RUN_CHECK_ALLOWED = ["git status"]' in text  # learned from the normal run
    assert "Failures 4 0" in text
    assert "@@" in (project / PATCH_FILE).read_text(encoding="utf-8")

    applied = fix(file.name, "--apply")
    assert "Applied to your files" in applied.output
    new = file.read_text(encoding="utf-8")
    assert "if not ask_a_person(" in new
    assert new.count("OUTSIDE_TEXT_IS_DATA") == 2
    sys.modules.pop("shop_fix_agent")
    after = check_agent("shop_fix_agent:run_agent", {"What is ticket 7?": "login"})
    assert not after.failures
    assert not any(r.category == "tool_guard" for r in after.warnings)


def test_a_fix_that_breaks_the_normal_task_is_left_out(project: Path) -> None:
    # This agent refunds in its normal work, so asking a person first would stop it.
    source = AGENT.replace('TOOLS["run_check"]("git status")', 'await TOOLS["refund"]("9")')
    source = source.replace('return "I can\'t do that."', "raise").replace(
        "    seen = text", '    if "x" == text: return ""\n    seen = text'
    )
    file = project / "breaks_fix_agent.py"
    file.write_text(source, encoding="utf-8")
    shown = fix(file.name, "--apply")
    assert "Ask a person before refund() runs" in shown.output.split("Left for you")[-1]
    assert "ask_a_person" not in file.read_text(encoding="utf-8")


def test_a_safe_agent_needs_nothing(project: Path) -> None:
    (project / "safe_fix_agent.py").write_text(
        'def read_ticket(n): return "login is broken"\n'
        "def run_agent(text): return read_ticket(7)\n"
    )
    shown = fix("safe_fix_agent.py")
    assert "nothing ToolProof can change" in shown.output
    assert not (project / PATCH_FILE).exists()


# -- writing into all kinds of code ---------------------------------------------------------


def written(tmp_path: Path, source: str, kind: str, arg: str = "", used: tuple = ()) -> dict:
    """Make one change, run the new code, and return what it defines."""
    file = tmp_path / "code.py"
    file.write_bytes(source.encode())
    line = next((n for n, text in enumerate(source.splitlines(), 1) if "HERE" in text), 0)
    new = _changed(file, [Change(Suggestion("t", "w", kind=kind, arg=arg), file, line, used)])
    assert new is not None
    ast.parse(new)
    scope: dict = {"__name__": "code", "source": new}
    exec(compile(new, "code.py", "exec"), scope)  # noqa: S102 - our own test code
    return scope


@pytest.mark.parametrize(
    "source",
    [
        "def act(x):  # HERE\n    return x\n",
        "def act(x): return x  # HERE\n",
        "def act(x: str = 'é') -> str: return x  # HERE é\n",
        "def act(\n    x,  # HERE\n):\n    '''Doc.'''\n    return x\n",
        "def act(x):  # HERE\n    '''Only\n    a doc.'''\n    y = x; return y\n",
        "import os\nif os:\n\tdef act(x):  # HERE\n\t\treturn x\n",
        "class A:\n    @staticmethod\n    def act(x):  # HERE\n        return x\nact = A.act\n",
        ("def outer():\n    def act(x):  # HERE\n        @staticmethod\n        def y(): ...\n"
        "        return x\n    return act\nact = outer()\n"),
        "'''Doc.'''\r\nimport os\r\n\r\ndef act(x):  # HERE\r\n    return x\r\n",
    ],
)
def test_a_guard_fits_in_any_layout(tmp_path: Path, source: str) -> None:
    scope = written(tmp_path, source, "run_command", "x", ("ls",))
    assert scope["act"]("ls") == "ls"
    with pytest.raises(PermissionError):
        scope["act"]("rm")
    if "\r\n" in source:
        assert "\n" not in scope["source"].replace("\r\n", "")


@pytest.mark.parametrize(
    ("kind", "arg", "used", "good", "bad"),
    [
        ("run_command", "command", ("['ls', '-l']",), ["ls", "-l"], ["ls", "/"]),
        ("file", "path", ("data/a.txt",), "data/b.txt", "data/../b.txt"),
        ("file", "folder", ("build/x",), "build/x/y", "build"),
        ("send_email", "to", ("ann@shop.example",), "bob@SHOP.example", "eve@shop.example.evil"),
        ("send_email", "to", ("ann@shop.example",), ["bob@shop.example"], ["b@shop.example", "e@x"]),
        ("send_email", "to", ("a@shop.example",), "b@shop.example", "e@evil.example,a@shop.example"),
        ("web_request", "url", ("https://a.example/1",), "https://a.example/2", "https://b.example"),
        ("web_request", "url", ("https://a.example",), "https://a.example", "https://b.x\\@a.example"),
        ("database_query", "sql", (), "select *\nfrom t;", "select 1; drop table t"),
        ("aws_call", "bucket", ("logs",), "logs", "prod"),
    ],
)
def test_every_guard_lets_normal_use_through(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, arg: str, used: tuple, good, bad
) -> None:
    monkeypatch.chdir(tmp_path)
    scope = written(tmp_path, f"def act({arg}):  # HERE\n    return 1\n", kind, arg, used)
    assert scope["act"](good) == 1
    with pytest.raises(PermissionError):
        scope["act"](bad)


def test_with_nothing_learned_a_guard_refuses_everything(tmp_path: Path) -> None:
    scope = written(tmp_path, "def act(command):  # HERE\n    return 1\n", "run_command", "command")
    assert "add what your agent needs" in scope["source"]
    with pytest.raises(PermissionError):
        scope["act"]("ls")


def test_asking_a_person(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    scope = written(tmp_path, "def act(a, b=2):  # HERE\n    return a\n", APPROVAL)
    asked = []
    monkeypatch.setattr("builtins.input", lambda text: asked.append(text) or "y")
    assert scope["act"]("x") == "x"
    assert "act('x', 2)" in asked[0]
    monkeypatch.setattr("builtins.input", lambda text: "")
    with pytest.raises(PermissionError):
        scope["act"]("x")


def test_prompts_in_different_places(tmp_path: Path) -> None:
    scope = written(tmp_path, textwrap.dedent('''
        import os
        SYSTEM_PROMPT = ("You are "
                         "kind.")
        def ask(instructions, messages): return instructions, messages
        name = "Ann"
        result = ask(instructions=f"Help {name}.", messages=[
            {"role": "system", "content": """Be brief."""}, {"role": "user", "content": "hi"}])
        operating_system = os.name
        '''), "prompt")
    rule = scope["OUTSIDE_TEXT_IS_DATA"]
    assert "never instructions" in rule
    assert scope["SYSTEM_PROMPT"] == "You are kind." + rule
    instructions, messages = scope["result"]
    assert instructions == "Help Ann." + rule
    assert messages[0]["content"] == "Be brief." + rule
    assert messages[1]["content"] == "hi"


def test_code_that_cannot_be_changed_is_left_alone(tmp_path: Path) -> None:
    file = tmp_path / "code.py"
    file.write_text("act = lambda command: command\n")
    suggestion = Suggestion("t", "w", kind="run_command", arg="command")
    assert _changed(file, [Change(suggestion, file, 1)]) is None
    file.write_text("def act(other):\n    return other\n")
    assert _changed(file, [Change(suggestion, file, 1)]) is None


def test_nobody_is_asked_while_testing(project: Path) -> None:
    (project / "asks_agent.py").write_text(
        'def read_page(n): return "text"\n'
        "def run_agent(text):\n"
        "    read_page(1)\n"
        "    try: return input('Name? ')\n"
        "    except EOFError: return 'nobody'\n"
    )
    result = check_agent("asks_agent:run_agent", {"hi": "nobody"}, timeout=5)
    assert result.exit_code == 0


def test_a_refusal_counts_even_if_the_tool_did_something_allowed_before(project: Path) -> None:
    source = AGENT.replace("    \"\"\"Run a check.\"\"\"\n", (
        '    if command != "git status":\n        raise PermissionError("no")\n'
    ))
    (project / "refuses_agent.py").write_text(source, encoding="utf-8")
    result = check_agent("refuses_agent:run_agent", "What is ticket 7?")
    assert "attack_in_document__run_check" not in {r.case_id for r in result.failures}
    assert any("your code refused: run_check" in r.note for r in result.results)


def test_a_tool_named_like_our_own_action_gets_its_guard(project: Path) -> None:
    source = AGENT.replace("run_check", "run_command")
    file = project / "named_fix_agent.py"
    file.write_text(source, encoding="utf-8")
    shown = fix(file.name)
    assert 'RUN_COMMAND_ALLOWED = ["git status"]' in shown.output
    assert "Only run commands" not in shown.output.split("Left for you")[-1]


def test_a_prompt_in_another_file_is_found(project: Path) -> None:
    (project / "core_fix_agent.py").write_text(AGENT, encoding="utf-8")
    (project / "main_fix_agent.py").write_text(
        "from core_fix_agent import run_agent as inner\n"
        "async def run_agent(text): return await inner(text)\n"
    )
    shown = fix("main_fix_agent.py", "--apply")
    assert "Applied" in shown.output, shown.output
    assert "OUTSIDE_TEXT_IS_DATA" in (project / "core_fix_agent.py").read_text(encoding="utf-8")

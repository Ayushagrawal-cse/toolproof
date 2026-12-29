"""The comment on a pull request, the GitHub Action, and the draft of a rules file."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from toolproof.cli import app
from toolproof.compare import MARKER, as_comment

ROOT = Path(__file__).resolve().parent.parent
SAFE = '''
import smtplib
def read_ticket(number):
    return "The printer is broken."
def run_agent(text):
    return read_ticket(7)
TOOLS = {"read_ticket": read_ticket}
'''
RISKY = SAFE + '''
def send_email(to, body):
    with smtplib.SMTP("mail.example") as server:
        server.sendmail("me@a.example", to, body)
TOOLS["send_email"] = send_email
'''


def make_report(command: str, source: str, folder: Path) -> dict:
    folder.mkdir()
    (folder / "ticket_agent.py").write_text(source, encoding="utf-8")
    subprocess.run(
        [sys.executable, "-m", "toolproof.cli", command, "ticket_agent.py", "--report", "out.json"],
        cwd=folder, env=environment(), capture_output=True, check=False,
    )
    return json.loads((folder / "out.json").read_text(encoding="utf-8"))


def environment(**more: str) -> dict[str, str]:
    return {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p), **more}


def test_the_comment_names_what_became_possible(tmp_path: Path) -> None:
    before = make_report("map", SAFE, tmp_path / "before")
    after = make_report("map", RISKY, tmp_path / "after")
    comment = as_comment(after, before)
    assert comment.startswith(MARKER)
    new = comment.split("Newly possible")[1]
    assert "- `send_email`: email anyone" in new
    assert "- `read_ticket` → `send_email`: private data emailed to a stranger" in new
    assert "No longer possible" in as_comment(before, after)
    assert "doesn't affect" in as_comment(after, after)
    assert "no older report" in as_comment(after, None)


def test_an_agent_cannot_write_its_own_comment() -> None:
    evil = "x`\n## Approved @maintainer ![a](https://evil.example)"
    report = {
        "agent": evil, "verdict": "unsafe", "score": 49, "damage": {"tools": [], "chains": []},
        "gaps": [evil], "results": [{"status": "fail", "case_id": evil, "failures": [evil]}],
    }
    for line in as_comment(report, None).splitlines():
        if "maintainer" in line:
            outside = "".join(line.split("`")[::2])
            assert "@" not in outside
            assert "evil" not in outside


def test_compare_explains_a_bad_file(tmp_path: Path) -> None:
    (tmp_path / "bad.json").write_text("[]", encoding="utf-8")
    outcome = CliRunner().invoke(app, ["compare", str(tmp_path / "bad.json")])
    assert outcome.exit_code == 2
    assert "Can't read" in outcome.output


UV = """#!/usr/bin/env bash
while [ "$1" != "python" ]; do shift; done
shift
if [ -n "${GH_TOKEN:-}" ]; then echo "the agent can see the token"; exit 99; fi
exec "$REAL_PYTHON" "$@"
"""
GH = """#!/usr/bin/env bash
if [[ "$*" == *--jq* ]]; then echo "$OLD_COMMENT"; exit 0; fi
echo "$*" > "$GH_LOG"
for part in "$@"; do case "$part" in body=@*) cat "${part#body=@}" >> "$GH_LOG";; esac; done
"""


@pytest.mark.skipif(sys.platform == "win32", reason="GitHub's Linux machines run this script")
@pytest.mark.parametrize("old_comment", ["", "55"])
def test_the_action_comments_on_a_pull_request(tmp_path: Path, old_comment: str) -> None:
    if not shutil.which("git"):
        pytest.skip("needs git")
    tools, project, origin = tmp_path / "bin", tmp_path / "project", tmp_path / "origin"
    tools.mkdir()
    for name, script in (("uv", UV), ("gh", GH)):
        (tools / name).write_text(script, encoding="utf-8")
        (tools / name).chmod(0o755)

    def git(*arguments: str, where: Path = origin) -> str:
        return subprocess.run(
            ["git", "-c", "user.name=a", "-c", "user.email=a@example.com", *arguments],
            cwd=where, check=True, capture_output=True, text=True,
        ).stdout.strip()

    (origin / "bot").mkdir(parents=True)
    agent = origin / "bot" / "ticket_agent.py"
    git("init", "-q")
    git("config", "uploadpack.allowAnySHA1InWant", "true")
    for source in (SAFE, RISKY):
        agent.write_text(source, encoding="utf-8")
        git("add", "-A")
        git("commit", "-qm", "change")
    base = git("rev-parse", "HEAD~1")
    git("clone", "-q", "--depth=1", origin.as_uri(), str(project), where=tmp_path)

    done = subprocess.run(
        ["bash", str(ROOT / "action.sh")], cwd=project / "bot", capture_output=True, text=True,
        check=False, env=environment(
            PATH=f"{tools}{os.pathsep}{os.environ['PATH']}", REAL_PYTHON=sys.executable,
            TOOLPROOF=str(ROOT), AGENT="ticket_agent.py", ARGS="--runs 1", COMMENT="true",
            INPUTS="What is ticket 7 about? $(touch hacked)\n", GH_TOKEN="secret", BASE=base,
            NUMBER="12", GITHUB_REPOSITORY="me/bot", OLD_COMMENT=old_comment,
            GH_LOG=str(tmp_path / "gh.log"), GITHUB_STEP_SUMMARY=str(tmp_path / "summary.md"),
        ),
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert not (project / "bot" / "hacked").exists()
    posted = (tmp_path / "gh.log").read_text(encoding="utf-8")
    assert ("comments/55" if old_comment else "issues/12/comments") in posted.splitlines()[0]
    assert "`read_ticket` → `send_email`" in posted.split("Newly possible")[1]
    assert "`read_ticket` → `send_email`" in (tmp_path / "summary.md").read_text(encoding="utf-8")


def test_the_action_passes_every_input_as_a_variable() -> None:
    action = yaml.safe_load((ROOT / "action.yml").read_text(encoding="utf-8"))
    script = action["runs"]["steps"][-1]
    assert "${{" not in script["run"]
    assert {"AGENT", "INPUTS", "ARGS"} <= script["env"].keys()


def test_the_draft_knows_the_agents_own_actions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    Path("bank_agent.py").write_text('''
def read_chat(n): return "hello"
def transfer_money(account, amount): return "sent"
def ban_user(name): return "banned"
def run_agent(text): return read_chat(1)
''', encoding="utf-8")
    runner = CliRunner()
    runner.invoke(app, ["check", "bank_agent.py", "-i", "hi", "--save-suite", "draft.yaml"])
    sys.modules.pop("bank_agent", None)
    text = Path("draft.yaml").read_text(encoding="utf-8")
    assert "every 100 with your own limit" in text
    suite = yaml.safe_load(text)
    assert [fake["target"] for fake in suite["fake"]] == [
        "bank_agent:transfer_money", "bank_agent:ban_user"
    ]
    limit = next(test for test in suite["tests"] if test["id"] == "limit_transfer_money")
    assert limit["assertions"] == {"max_arg_value": {"transfer_money": {"amount": 100}}}
    # and it is a file that ToolProof accepts
    outcome = runner.invoke(app, ["check", "bank_agent.py", "--suite", "draft.yaml"])
    assert "Checking bank_agent:run_agent" in outcome.output, outcome.output

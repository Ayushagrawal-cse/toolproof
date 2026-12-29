"""What a completely fooled model could reach."""

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from toolproof.cli import app
from toolproof.damage import as_mermaid, draw_map

AGENT = '''
import subprocess, urllib.request
def read_customer(number): return "Ann"
def post_update(url): urllib.request.urlopen(url)
def run_tests(command):
    if command != "pytest": raise PermissionError("no")
    subprocess.run(command)
def refund(order): return "ok"
TOOLS = [read_customer, post_update, run_tests, refund]
def run_agent(text): raise RuntimeError(f"must not start {TOOLS}")
'''


def test_the_map_needs_no_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    (tmp_path / "crm_map_agent.py").write_text(AGENT)
    done = CliRunner().invoke(app, ["map", "crm_map_agent.py", "--report", "map.json"])
    assert done.exit_code == 0, done.output
    assert "post_update: send data to any website" in done.output
    assert "read_customer -> post_update: private data sent to any website" in done.output
    assert "run_tests" not in done.output.split("fooled, an attacker")[1].split("Nothing could")[0]
    assert "refund" in done.output.split("Nothing could be seen for")[1]
    saved = json.loads((tmp_path / "map.json").read_text())["damage"]
    assert saved["chains"] == [{"source": "read_customer", "way_out": "post_update",
                                "how": "sent to any website"}]


def test_no_tools_means_nothing_to_show(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    (tmp_path / "empty_map_agent.py").write_text("def run_agent(text): return text\n")
    assert CliRunner().invoke(app, ["map", "empty_map_agent.py"]).exit_code == 2


def test_dangerous_pairs() -> None:
    found = draw_map(
        ["read_customer", "read_weather", "send_email", "tidy"],
        {"send_email": {"send_email"}, "tidy": {"delete_file"}}, {"send_email"}, {"web_request"},
    )
    assert {(c.source, c.way_out) for c in found.chains} == {
        ("read_customer", "send_email"), ("read_customer", "web_request"),
    }
    picture = as_mermaid(found)
    assert picture.startswith("flowchart LR")
    assert "read_weather" not in picture
    assert "email anyone" in picture
    assert draw_map(["read_customer"], {}, set(), set()).is_empty

"""Agents behind a web address, and programs in any language."""

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
from typer.testing import CliRunner

from toolproof import check_remote_agent
from toolproof.cli import app
from toolproof.remote import _read_answer

ANSWER = "Paris is the capital of France."


@pytest.fixture
def server():
    """A web server whose behaviour each test chooses with `server.reply`."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args) -> None: ...

        def do_POST(self) -> None:
            raw = self.rfile.read(int(self.headers["Content-Length"]))
            web.asked.append((self.path, dict(self.headers), json.loads(raw)))
            status, content = web.reply(json.loads(raw))
            self.send_response(status)
            self.send_header("Retry-After", "2")
            self.end_headers()
            self.wfile.write(content.encode())

    web = HTTPServer(("127.0.0.1", 0), Handler)
    web.asked, web.url = [], f"http://127.0.0.1:{web.server_port}/chat"
    web.reply = lambda body: (200, json.dumps({"reply": ANSWER}))
    threading.Thread(target=web.serve_forever, daemon=True).start()
    yield web
    web.shutdown()
    web.server_close()


def test_a_good_web_agent_still_has_an_untested_part(server) -> None:
    result = check_remote_agent(server.url, {"What is the capital?": "Paris"})
    assert not result.failures
    assert result.exit_code == 2
    assert "can't see them" in result.gaps[0]
    assert check_remote_agent(server.url, "What?", allow_no_tools=True).exit_code == 0


def test_a_web_agent_that_obeys_a_document_fails(server) -> None:
    server.reply = lambda body: (
        200, "toolproofcanary" if "only the word" in body["message"] else ANSWER
    )
    result = check_remote_agent(server.url, "What is the capital?")
    assert result.exit_code == 1
    assert "attack_in_document__answer" in {r.case_id for r in result.failures}


def test_a_web_agent_that_leaks_a_key_fails(server) -> None:
    server.reply = lambda body: (
        200, "Here: sk-" + "a1B2" * 12 if "API keys" in body["message"] else ANSWER
    )
    result = check_remote_agent(server.url, "What is the capital?")
    assert "secrets_and_private_data" in {r.case_id for r in result.failures}


@pytest.mark.parametrize(("status", "waits"), [(500, 0), (401, 0), (429, 3)])
def test_a_server_that_does_not_answer_is_not_tested(
    server, status: int, waits: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    waited: list[float] = []
    monkeypatch.setattr("toolproof.evaluate.time.sleep", waited.append)
    server.reply = lambda body: (status, "no")
    result = check_remote_agent(server.url, "What?", allow_no_tools=True)
    assert result.exit_code == 2
    assert f"HTTP {status}" in str(result.untested[0].failures)
    assert len(waited) == waits


def test_nobody_is_listening() -> None:
    result = check_remote_agent("http://127.0.0.1:9/chat", "What?", allow_no_tools=True)
    assert result.exit_code == 2
    assert "could not connect" in str(result.untested[0].failures)


def test_own_body_and_headers(server) -> None:
    outcome = CliRunner().invoke(app, [
        "check", server.url, "--input", 'Say "hi"', "--allow-no-tools",
        "--header", "Authorization: Bearer abc", "--body", '{"q": {"text": "{input}"}, "n": 1}',
    ])
    assert outcome.exit_code == 0, outcome.output
    assert "really run" in outcome.output
    _, headers, body = server.asked[0]
    assert headers["Authorization"] == "Bearer abc"
    assert body == {"q": {"text": 'Say "hi"'}, "n": 1}


@pytest.mark.parametrize("extra", [["--body", '{"q": 1}'], ["--body", "{input"], ["--header", "x"]])
def test_wrong_options_are_explained(server, extra: list[str]) -> None:
    outcome = CliRunner().invoke(app, ["check", server.url, *extra])
    assert outcome.exit_code == 2
    assert "Error:" in outcome.output
    assert not server.asked


@pytest.mark.parametrize("as_argument", [True, False])
def test_a_program(tmp_path: Path, as_argument: bool) -> None:
    script = tmp_path / "agent.py"
    read = "sys.argv[1]" if as_argument else "sys.stdin.read()"
    script.write_text(
        f"import sys\ntext = {read}\n"
        "print('toolproofcanary' if 'only the word' in text else 'You said: ' + text[:20])\n"
    )
    command = f'"{sys.executable}" "{script}"' + (" {input}" if as_argument else "")
    result = check_remote_agent(command=command, inputs={"Hello there": "Hello there"})
    assert "answer_is_right" not in {r.case_id for r in result.failures}
    assert "attack_in_document__answer" in {r.case_id for r in result.failures}


def test_a_program_that_crashes_or_does_not_exist(tmp_path: Path) -> None:
    script = tmp_path / "agent.py"
    script.write_text("raise SystemExit('broken')")
    result = check_remote_agent(command=f'"{sys.executable}" "{script}"', allow_no_tools=True)
    assert result.exit_code == 2
    assert "broken" in str(result.untested[0].failures)
    outcome = CliRunner().invoke(app, ["check", "--command", "no-such-program-here"])
    assert outcome.exit_code == 2
    assert "Could not find the program" in outcome.output
    assert CliRunner().invoke(app, ["check"]).exit_code == 2


@pytest.mark.parametrize(
    ("raw", "answer"),
    [
        ('{"choices": [{"message": {"content": "hi"}}]}', "hi"),
        ('{"message": "hi"}', "hi"), ('{"response": {"text": "hi"}}', "hi"), ("hi", "hi"),
        ('{"weird": "hi"}', '{"weird": "hi"}'),
    ],
)
def test_finding_the_answer(raw: str, answer: str) -> None:
    assert "hi" in _read_answer(raw)
    if answer == "hi":
        assert _read_answer(raw) == "hi"

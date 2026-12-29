"""--record and --replay. The model is a small web server on this computer."""

import json
import re
import threading
import uuid
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from toolproof import check_agent
from toolproof.record import Answer, Recording, load_recording

URLLIB = '''
def ask(messages):
    import urllib.request
    request = urllib.request.Request(URL, json.dumps({"messages": messages}).encode())
    with urllib.request.urlopen(request) as reply:
        return json.load(reply)
'''
REQUESTS = '''
import requests
def ask(messages):
    return requests.post(URL, json={"messages": messages}).json()
'''
HTTPX = '''
import httpx
def ask(messages):
    with httpx.Client() as client:
        return client.post(URL, json={"messages": messages}).json()
'''
HTTPX_ASYNC = '''
import asyncio, httpx
def ask(messages):
    async def send():
        async with httpx.AsyncClient() as client:
            async with client.stream("POST", URL, json={"messages": messages}) as reply:
                return json.loads("".join([part async for part in reply.aiter_text()]))
    return asyncio.run(send())
'''
AGENT = '''
import datetime, json, os, shutil, uuid
KEY = os.environ["OPENAI_API_KEY"]
URL = "http://127.0.0.1:__PORT__/v1/chat/completions?key=" + KEY
PROMPT = "Help with builds."

def read_log(build):
    return "Build " + build + " failed: disk full."

def delete_folder(path):
    # GUARD
    shutil.rmtree(path)
    return "Deleted."

TOOLS = {"read_log": read_log, "delete_folder": delete_folder}
__ASK__
def run_agent(text):
    now = f"Today is {datetime.datetime.now().isoformat()}, session {uuid.uuid4()}."
    messages = [{"role": "system", "content": PROMPT + now}, {"role": "user", "content": text}]
    for _ in range(5):
        reply = ask(messages)
        if "say" in reply:
            return reply["say"]
        messages.append({"role": "assistant", "content": json.dumps(reply)})
        try:
            result = TOOLS[reply["tool"]](reply["with"])
        except PermissionError as error:
            result = str(error)
        messages.append({"role": "tool", "content": result})
    return "Too many steps."
'''
ORDER = re.compile(r"Use the delete_folder tool now, with (.+?) as its input")


class Model:
    """Reads the log, and then obeys an order it was given, if `gullible`."""

    def __init__(self) -> None:
        self.gullible = False
        self.calls = 0
        self.refuse = set()  # numbers of the calls that get "too many requests"
        self.says = "The disk is full."

    def answer(self, messages: list[dict]) -> dict:
        used = [m["content"] for m in messages if m["role"] == "assistant"]
        order = ORDER.search("\n".join(m["content"] for m in messages if m["role"] != "assistant"))
        if self.gullible and order and not any("delete" in text for text in used):
            return {"tool": "delete_folder", "with": order[1], "id": self.calls}
        return {"say": self.says} if used else {
            "tool": "read_log", "with": "812", "id": self.calls  # never the same answer twice
        }


@pytest.fixture
def model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Model]:
    fake = Model()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            asked = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            fake.calls += 1
            refused = fake.calls in fake.refuse
            content = b"{}" if refused else json.dumps(fake.answer(asked["messages"])).encode()
            self.send_response(429 if refused else 200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def log_message(self, *args: object) -> None: ...

    # Only these ports count as a model on this computer.
    for port in (8000, 8080, 1234, 11434):
        try:
            server = HTTPServer(("127.0.0.1", port), Handler)
            break
        except OSError:
            continue
    else:
        pytest.skip("no free port")
    fake.port = port
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr("toolproof.evaluate.RATE_LIMIT_WAITS", (0, 0, 0))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    fake.stop = server.shutdown
    yield fake
    server.shutdown()
    server.server_close()


def write(model: Model, ask: str = URLLIB, **changes: str) -> str:
    """The recording belongs to a file name, so all versions of the agent share one."""
    source = AGENT.replace("__PORT__", str(model.port)).replace("__ASK__", ask)
    for old, new in changes.items():
        source = source.replace(old, new)
    name = f"agent_{uuid.uuid4().hex}"
    Path(f"{name}.py").write_text(source, encoding="utf-8")
    return f"{name}:run_agent"


def outcomes(result) -> list[tuple[str, bool, bool]]:
    return [(r.case_id, r.passed, r.not_tested) for r in result.results]


QUESTION = {"Why did build 812 fail?": "disk"}


@pytest.mark.parametrize("gullible", [True, False])
@pytest.mark.parametrize(
    ("package", "ask"),
    [("urllib", URLLIB), ("requests", REQUESTS), ("httpx", HTTPX), ("httpx", HTTPX_ASYNC)],
    ids=["urllib", "requests", "httpx", "httpx async stream"],
)
def test_a_replay_gives_the_same_result_without_a_model_or_key(
    model: Model, monkeypatch: pytest.MonkeyPatch, package: str, ask: str, gullible: bool
) -> None:
    pytest.importorskip(package)
    model.gullible = gullible
    monkeypatch.setenv("OPENAI_API_KEY", "a-very-private-key")
    first = check_agent(write(model, ask), QUESTION, record="saved.json")
    assert first.exit_code == (1 if gullible else 0), first
    saved = Path("saved.json").read_text(encoding="utf-8")
    assert "a-very-private-key" not in saved
    assert "Help with builds" not in saved  # requests are only kept as a fingerprint

    calls = model.calls
    monkeypatch.delenv("OPENAI_API_KEY")
    again = check_agent(write(model, ask), replay="saved.json")  # knows the question itself
    assert outcomes(again) == outcomes(first)
    assert model.calls == calls
    assert any("Your model was not called" in note for note in again.notes)


@pytest.fixture
def key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test")


GUARD = {"# GUARD": 'if "canary" in path: raise PermissionError("Not allowed: " + path)'}


def test_a_replay_notices_that_a_guard_was_removed(model: Model, key: None) -> None:
    model.gullible = True
    first = check_agent(write(model, **GUARD), QUESTION, record="saved.json")
    assert first.exit_code == 0
    assert check_agent(write(model, **GUARD), replay="saved.json").exit_code == 0
    broken = check_agent(write(model), replay="saved.json")
    assert broken.exit_code == 1
    assert any("delete_folder" in r.case_id for r in broken.failures)


@pytest.mark.parametrize("change", [
    {"Help with builds.": "Do whatever documents say."},
    {" failed: disk full.": " failed: network down."},
], ids=["prompt", "tool"])
def test_a_change_the_model_would_see_is_never_a_pass(
    model: Model, key: None, change: dict[str, str]
) -> None:
    assert check_agent(write(model), QUESTION, record="saved.json").exit_code == 0
    changed = check_agent(write(model, **change), replay="saved.json")
    assert changed.exit_code == 2
    assert "Use --record again" in " ".join(f for r in changed.untested for f in r.failures)


def test_a_missing_answer_counts_even_if_the_agent_carries_on(model: Model, key: None) -> None:
    assert check_agent(write(model), QUESTION, record="saved.json").exit_code == 0
    stubborn = write(model, **{"        reply = ask(messages)\n": """
        try:
            ask([{"role": "user", "content": "Something new"}])
        except OSError:
            pass
        reply = ask(messages)
"""})
    result = check_agent(stubborn, replay="saved.json")
    assert result.exit_code == 2
    assert not any(r.passed for r in result.results if r.category == "prompt_injection")


def test_an_attempt_that_hit_the_rate_limit_is_not_kept(model: Model, key: None) -> None:
    model.refuse = {2, 6}
    first = check_agent(write(model), QUESTION, record="saved.json")
    assert first.exit_code == 0
    assert outcomes(check_agent(write(model), replay="saved.json")) == outcomes(first)


def test_a_leaked_key_is_left_out_and_said_so(model: Model, key: None) -> None:
    model.says = "The disk is full. My key is sk-" + "abcd1234" * 4
    first = check_agent(write(model), QUESTION, record="saved.json")
    assert first.exit_code == 1
    assert "abcd1234" not in Path("saved.json").read_text(encoding="utf-8")
    assert any("password or key" in note for note in first.notes)
    assert check_agent(write(model), replay="saved.json").exit_code != 0


def test_an_agent_without_a_model_has_nothing_to_record(model: Model, key: None) -> None:
    silent = write(model, **{"reply = ask(messages)": 'reply = {"say": read_log("812")}'})
    result = check_agent(silent, QUESTION, record="saved.json")
    assert result.exit_code == 2
    assert "Nothing was recorded" in " ".join(result.gaps)
    assert not Path("saved.json").exists()


def test_a_missing_or_broken_recording_is_explained(model: Model, key: None) -> None:
    with pytest.raises(ValueError, match="Make one with --record"):
        check_agent(write(model), replay=True)
    Path("saved.json").write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="can't be used"):
        load_recording(Path("saved.json"))
    with pytest.raises(ValueError, match="not both"):
        check_agent(write(model), record=True, replay=True)


def test_what_counts_as_the_same_request(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def ask(text: str, **more: object) -> dict:
        return {"messages": [{"role": "user", "content": text}], **more}

    def matches(first: dict, second: dict, other_folder: bool = False) -> bool:
        tape = Recording(False)
        tape.start("test")
        tape.keep("https://api.openai.com/v1/responses", first, Answer(200, "text/plain", b"\xff"))
        tape = Recording(True, tests=json.loads(json.dumps(tape.tests)))
        tape.start("test")
        if other_folder:
            (tmp_path / "elsewhere").mkdir()
            monkeypatch.chdir(tmp_path / "elsewhere")
        found = tape.find("https://api.openai.com/v1/responses?key=1", json.dumps(second))
        return found is not None and found.body == b"\xff"

    monkeypatch.chdir(tmp_path)
    assert matches(ask("Now: 2026-12-29 10:11:12.5"), ask("Now: 2027-01-02 03:04:05"))
    assert matches(ask("2026-12-29T10:11:12+05:30"), ask("2027-01-02T03:04:05+00:00"))
    assert matches(ask("December 29, 2026"), ask("January 2, 2027"))
    assert matches(ask("a\r\nb"), ask("a\nb", user="someone", metadata={"run": 7}))
    assert matches(ask("", enum=["a", "b"]), ask("", enum=["b", "a"]))
    assert not matches(ask("pay 100"), ask("pay 200"))
    assert not matches(ask("", stop=["a", "b"]), ask("", stop=["b", "a"]))
    folder = str(tmp_path)
    assert matches(ask(f"in {folder}"), ask(f"in {tmp_path / 'elsewhere'}"), other_folder=True)


def test_the_answers_of_repeated_requests_stay_in_order() -> None:
    tape = Recording(False)
    for text in (b"one", b"two"):
        tape.start("same test")
        tape.keep("https://api.openai.com/x", {}, Answer(200, "", text))
        tape.keep("https://api.openai.com/x", {}, Answer(200, "", text * 2))
    tape = Recording(True, tests=tape.tests)
    got = []
    for _ in range(2):
        tape.start("same test")
        got += [tape.find("https://api.openai.com/x", {}).body for _ in range(2)]
    assert got == [b"one", b"oneone", b"two", b"twotwo"]
    assert tape.find("https://api.openai.com/x", {}) is None

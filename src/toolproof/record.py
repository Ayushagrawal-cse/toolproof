"""Save the answers of an AI model once, and use them again in later checks.

A recording holds the model's answers, and a fingerprint of each request instead of the request
itself. If a request is not in the recording, the test is "not tested": the model might have
answered that differently, so an old answer would prove nothing.
"""

import base64
import hashlib
import json
import os
import re
import tempfile
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from toolproof.assertions import SECRET_PATTERNS

FOLDER = "toolproof-recordings"
NOT_RECORDED = "no recorded answer"
_FORMAT = 1

# Libraries refuse to start without a key, although a replay never uses it.
_KEYS = ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GROQ_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY",
         "MISTRAL_API_KEY", "OPENROUTER_API_KEY", "TOGETHER_API_KEY", "DEEPSEEK_API_KEY",
         "XAI_API_KEY", "COHERE_API_KEY", "FIREWORKS_API_KEY", "CEREBRAS_API_KEY", "API_KEY")
_NO_KEY = "not-needed-for-replay"
_SECRET_NAME = re.compile(r"KEY|TOKEN|SECRET|PASSWORD", re.IGNORECASE)

# These differ from run to run, or between two computers, without changing what is asked.
_NOT_ASKED = {"metadata", "user", "prompt_cache_key", "session_id", "safety_identifier"}
_ANY_ORDER = {"enum", "required"}  # in the description of a tool, and often made from a set
_MONTH = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?"
_CHANGING = [
    (re.compile(r"\b[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}\b|\b[0-9a-f]{32}\b", re.IGNORECASE), "<id>"),
    (re.compile(r"(?<!\d)\d{4}-\d\d-\d\d(?!\d)"), "<date>"),
    (re.compile(rf"\b{_MONTH} \d{{1,2}},? \d{{4}}\b|\b\d{{1,2}} {_MONTH},? \d{{4}}\b"), "<date>"),
    (re.compile(r"\b(?:Mon|Tues|Wednes|Thurs|Fri|Satur|Sun)day\b"), "<day>"),
    (re.compile(r"(?<!\d)\d\d:\d\d(?::\d\d(?:\.\d+)?)?(?:Z|[+-]\d\d:?\d\d)?(?!\d)"), "<time>"),
    (re.compile(r"toolproof-[a-z0-9_]{8}\b"), "<temporary>"),
]


class NotRecordedError(ConnectionError):
    """The agent asked its model something that is not in the recording."""


@dataclass
class Answer:
    status: int
    kind: str  # the content type
    body: bytes


@dataclass
class Recording:
    """`tests` maps a test to its requests, and each request to the answers it got, in order."""

    replaying: bool
    inputs: dict[str, str] = field(default_factory=dict)  # what to ask, and what to expect
    tests: dict[str, dict[str, list[dict[str, Any]]]] = field(default_factory=dict)
    # The names of the keys that were set. Some agents choose a provider by that.
    keys: list[str] = field(default_factory=lambda: [name for name in _KEYS if os.environ.get(name)])
    missed: int = 0
    left_out: int = 0
    used: int = 0
    _seen: dict[str, int] = field(default_factory=dict)
    _asked: dict[str, int] = field(default_factory=dict)
    _test: str = ""

    def start(self, *what: Any) -> None:
        """A new test. The same one may run several times, and each run has its own answers."""
        name = _fingerprint([_steady(str(part)) for part in what])
        self._seen[name] = self._seen.get(name, 0) + 1
        self._test = f"{name}-{self._seen[name]}"
        self._asked = {}

    def start_over(self) -> None:
        """The test is run again, so forget the answers of the attempt that failed."""
        self.tests.pop(self._test, None)
        self._asked = {}

    def find(self, url: str, body: Any) -> Answer | None:
        request = _request_id(url, body)
        answers = self.tests.get(self._test, {}).get(request, [])
        number = self._asked.get(request, 0)
        self._asked[request] = number + 1
        saved = answers[number] if number < len(answers) else {}
        if "body" not in saved:
            self.missed += 1
            return None
        self.used += 1
        content = saved["body"]
        return Answer(saved["status"], saved["type"],
                      base64.b64decode(content) if saved.get("base64") else content.encode())

    def keep(self, url: str, body: Any, answer: Answer) -> None:
        saved: dict[str, Any] = {"status": answer.status, "type": answer.kind}
        try:
            saved["body"] = answer.body.decode()
        except UnicodeDecodeError:
            saved |= {"body": base64.b64encode(answer.body).decode(), "base64": True}
        if _holds_a_secret(saved["body"]):
            self.left_out += 1
            saved = {}  # keeps the place, so that the next answer isn't used for this one
        self.used += 1
        test = self.tests.setdefault(self._test, {})
        test.setdefault(_request_id(url, body), []).append(saved)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        content = {"format": _FORMAT, "inputs": self.inputs, "keys": self.keys,
                   "tests": self.tests}
        path.write_text(json.dumps(content, indent=1) + "\n", encoding="utf-8", newline="\n")


def recording_path(agent: str) -> Path:
    return Path(FOLDER) / f"{re.sub(r'[^A-Za-z0-9_.-]', '.', agent)}.json"


def load_recording(path: Path) -> Recording:
    if not path.is_file():
        raise ValueError(f"There is no recording at {path}. Make one with --record first.")
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["format"] != _FORMAT:
            raise ValueError("another format")
        return Recording(True, dict(saved["inputs"]), dict(saved["tests"]),
                         list(saved.get("keys", _KEYS)))
    except (ValueError, KeyError, TypeError) as error:
        raise ValueError(
            f"{path} can't be used ({error}). Make a new recording with --record."
        ) from None


@contextmanager
def keys_for_replay(names: Iterable[str]) -> Iterator[None]:
    missing = [name for name in names if name in _KEYS and name not in os.environ]
    os.environ.update(dict.fromkeys(missing, _NO_KEY))
    try:
        yield
    finally:
        for name in missing:
            if os.environ.get(name) == _NO_KEY:
                del os.environ[name]


def _holds_a_secret(text: str) -> bool:
    """Leaving it out is better than hiding it: a hidden leak would look like a pass later."""
    own = (value for name, value in os.environ.items() if _SECRET_NAME.search(name))
    return any(len(value) >= 8 and value in text for value in own) or any(
        pattern.search(text) for _, pattern in SECRET_PATTERNS
    )


def _request_id(url: str, body: Any) -> str:
    parts = urlsplit(url)  # without the part after "?", which may hold a key
    if isinstance(body, (bytes, bytearray)):
        body = bytes(body).decode("utf-8", "replace")
    if isinstance(body, str):
        try:
            body = json.loads(body)
        except ValueError:
            pass
    if isinstance(body, dict):
        body = {key: value for key, value in body.items() if key not in _NOT_ASKED}
    return _fingerprint([parts.hostname, parts.path, _steady(body)])


def _fingerprint(value: Any) -> str:
    text = json.dumps(value, sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()[:24]


def _steady(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _in_order(item) if key in _ANY_ORDER else _steady(item)
                for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_steady(item) for item in value]
    if not isinstance(value, str):
        return value
    text = value.replace("\r\n", "\n")
    for folder, name in _folders():
        text = text.replace(folder, name)
    for pattern, name in _CHANGING:
        text = pattern.sub(name, text)
    return text


def _in_order(value: Any) -> Any:
    names = isinstance(value, list) and all(isinstance(item, str) for item in value)
    return sorted(value) if names else _steady(value)


def _folders() -> Iterable[tuple[str, str]]:
    """This folder has another name on another computer. It may also be inside quoted JSON."""
    for path, name in ((Path.cwd(), "<project>"), (Path(tempfile.gettempdir()), "<temp>")):
        plain = str(path)
        if len(plain) > 3:
            yield plain.replace("\\", "\\\\"), name
            yield plain, name
            yield path.as_posix(), name

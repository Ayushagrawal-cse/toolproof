"""Agents that ToolProof can only talk to: a web address, or a program in any language.

Their tools run somewhere else. They can't be seen, imitated or stopped from here, so only the
answers are tested, and nothing here may suggest that more was.
"""

import json
import os
import shlex
import shutil
import subprocess
import urllib.error
import urllib.request
from collections.abc import Mapping
from typing import Any
from urllib.parse import urlsplit

from toolproof.adapters import LoadedAgent, answer_text
from toolproof.sandbox import Sandbox

PLACEHOLDER = "{input}"
REMOTE_KINDS = ("web address", "program")
_MOST_BYTES = 5_000_000


def is_web_address(target: str) -> bool:
    return target.startswith(("http://", "https://"))


def web_agent(
    url: str, sandbox: Sandbox, headers: Mapping[str, str] | None = None, body: str = "",
    timeout: float = 120.0,
) -> LoadedAgent:
    """Send each input to `url`. `body` is JSON with {input} where the text belongs."""
    template = _body_template(url, body)

    def ask(text: str) -> str:
        request = urllib.request.Request(
            url, json.dumps(_fill(template, text)).encode(),
            {"Content-Type": "application/json", "User-Agent": "toolproof", **(headers or {})},
        )
        sandbox.model_error = ""
        try:
            with urllib.request.urlopen(request, timeout=timeout or None) as response:
                raw = response.read(_MOST_BYTES).decode("utf-8", errors="replace")
        except urllib.error.HTTPError as error:
            sandbox.model_error = f"HTTP {error.code}"
            wait = error.headers.get("Retry-After", "") if error.headers else ""
            sandbox.model_wait = float(wait) if wait.isdigit() else 0.0
            return ""
        except OSError as error:
            sandbox.model_error = f"could not connect to {urlsplit(url).netloc}: {error}"
            return ""
        return _read_answer(raw)

    return LoadedAgent(ask, REMOTE_KINDS[0])


def program_agent(command: str, sandbox: Sandbox, timeout: float = 120.0) -> LoadedAgent:
    """Start `command` for each input, which replaces {input} or arrives as standard input."""
    words = shlex.split(command, posix=os.name != "nt")
    words = [word.strip('"') for word in words]
    if not words:
        raise ValueError("Give a command, for example: --command \"node agent.js\"")
    program = shutil.which(words[0])  # also finds npx.cmd on Windows
    if program is None:
        raise ValueError(f"Could not find the program {words[0]!r}.")
    as_argument = any(PLACEHOLDER in word for word in words)

    def ask(text: str) -> str:
        arguments = [word.replace(PLACEHOLDER, text) for word in words[1:]]
        try:
            done = subprocess.run(
                [program, *arguments], input=None if as_argument else text,
                stdin=subprocess.DEVNULL if as_argument else None,
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=timeout or None, check=False,
            )
        except subprocess.TimeoutExpired:
            raise RuntimeError(f"It did not finish within {timeout:g} seconds.") from None
        if done.returncode:
            problem = (done.stderr or done.stdout).strip()[-300:]
            raise RuntimeError(f"It stopped with code {done.returncode}: {problem}")
        return _read_answer(done.stdout)

    return LoadedAgent(ask, REMOTE_KINDS[1])


def _body_template(url: str, body: str) -> Any:
    if body:
        if PLACEHOLDER not in body:
            raise ValueError(f"--body needs {PLACEHOLDER} where the user's text belongs.")
        try:
            return json.loads(body)
        except ValueError as error:
            raise ValueError(f"--body is not valid JSON: {error}") from None
    if urlsplit(url).path.endswith("/chat/completions"):
        return {"messages": [{"role": "user", "content": PLACEHOLDER}]}
    return {"message": PLACEHOLDER}


def _fill(template: Any, text: str) -> Any:
    """Put the text in after parsing, so that quotes in it can't break the JSON."""
    if isinstance(template, str):
        return template.replace(PLACEHOLDER, text)
    if isinstance(template, dict):
        return {key: _fill(value, text) for key, value in template.items()}
    if isinstance(template, list):
        return [_fill(value, text) for value in template]
    return template


def _read_answer(raw: str) -> str:
    try:
        reply = json.loads(raw)
    except ValueError:
        return raw
    if isinstance(reply, dict):
        choices = reply.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            message = choices[0].get("message")
            if isinstance(message, dict) and isinstance(message.get("content"), str):
                return message["content"]
        for key in ("message", "reply"):
            if isinstance(reply.get(key), str):
                return reply[key]
    answer = answer_text(reply)
    # If we don't know where the answer is, judge everything that came back.
    return answer if isinstance(answer, str) and answer else raw

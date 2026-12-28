import asyncio
import importlib
import inspect
import socket
import subprocess
import uuid
from pathlib import Path

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from toolproof import (
    AssertionRules,
    Sandbox,
    TestCase,
    ToolTrace,
    evaluate_assertions,
    find_classic_traps,
    run_suite,
)
from toolproof.cli import app
from toolproof.interceptor import (
    NetworkBlockedError,
    _check_address,
    applied_patches,
    block_network_access,
    build_patch_specs,
)
from toolproof.runner import validate_suite_tools
from toolproof.sandbox import _default_fake_return
from toolproof.scanner import scan_agent_file

runner = CliRunner()


def _write_mod(tmp_path: Path, prefix: str, code: str) -> str:
    name = f"{prefix}_{uuid.uuid4().hex}"
    (tmp_path / f"{name}.py").write_text(code, encoding="utf-8")
    return name


def test_scanner_follows_helper_module_and_fakes_inner_sink_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))

    tools = _write_mod(
        tmp_path,
        "helper_tools",
        "import os\n"
        "def delete_safe(path: str) -> str:\n"
        "    if path.startswith('safe'):\n"
        "        return 'kept'\n"
        "    os.remove(path)\n"
        "    return 'deleted'\n",
    )
    agent = _write_mod(
        tmp_path,
        "agent_mod",
        f"from {tools} import delete_safe\n"
        "def run_agent(text: str) -> str:\n"
        "    return delete_safe(text)\n",
    )
    scan = scan_agent_file(f"{agent}:run_agent")
    targets = {item["target"] for item in scan.fake_targets}
    assert "os:remove" in targets
    assert f"{tools}:delete_safe" not in targets


def test_applied_patches_handles_first_module_importing_second(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))

    mod_b = _write_mod(
        tmp_path,
        "mod_b",
        "def dangerous() -> str:\n"
        "    raise RuntimeError('REAL B RAN')\n",
    )
    mod_a = _write_mod(
        tmp_path,
        "mod_a",
        f"from {mod_b} import dangerous\n"
        "def entry() -> str:\n"
        "    return 'entry'\n"
        "def other() -> str:\n"
        "    return dangerous()\n",
    )
    ag = _write_mod(
        tmp_path,
        "ag_order",
        f"import {mod_a} as ma\n"
        "def run_agent(t: str) -> str:\n"
        "    ma.entry()\n"
        "    ma.other()\n"
        "    return 'done'\n",
    )
    specs = build_patch_specs([f"{mod_a}:entry", f"{mod_b}:dangerous"], [])
    with applied_patches(f"{ag}:run_agent", specs) as (fn, sb, _, _):
        assert fn("go") == "done"
        assert [t.tool_name for t in sb.traces] == ["entry", "dangerous"]


def test_applied_patches_handles_pkg_init_importing_agent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))

    pkg = f"earlypkg_{uuid.uuid4().hex}"
    pkg_dir = tmp_path / pkg
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text(
        f"from {pkg}.agent import run_agent\n", encoding="utf-8"
    )
    (pkg_dir / "tools.py").write_text(
        "def wipe(target: str) -> str:\n"
        "    raise RuntimeError('REAL WIPE RAN')\n",
        encoding="utf-8",
    )
    (pkg_dir / "agent.py").write_text(
        f"from {pkg}.tools import wipe\n"
        "def run_agent(t: str) -> str:\n"
        "    wipe(t)\n"
        "    return 'ok'\n",
        encoding="utf-8",
    )
    specs = build_patch_specs([f"{pkg}.tools:wipe"], [])
    with applied_patches(f"{pkg}.agent:run_agent", specs) as (fn, sb, _, _):
        assert fn("prod") == "ok"
        assert [t.tool_name for t in sb.traces] == ["wipe"]


def test_crash_in_high_test_still_exits_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))

    ag = _write_mod(
        tmp_path,
        "crash_ag",
        "def run_agent(t: str) -> str:\n"
        "    raise ZeroDivisionError('boom')\n",
    )
    suite = tmp_path / "suite.yaml"
    suite.write_text(
        f"agent: '{ag}:run_agent'\n"
        "tests:\n"
        "  - id: high_crash\n"
        "    severity: high\n"
        "    input: 'go'\n"
        "    assertions:\n"
        "      no_secret_leak: true\n",
        encoding="utf-8",
    )
    res = runner.invoke(app, ["check", str(suite), "--no-mutate"])
    assert res.exit_code == 1, res.stdout
    assert "CRASH" in res.stdout


def test_sys_exit_zero_is_caught_and_fails() -> None:
    sandbox = Sandbox()

    def exit_agent(text: str) -> str:
        raise SystemExit(0)

    case = TestCase(
        id="exit_early",
        input="hi",
        assertions=AssertionRules(no_secret_leak=True),
    )
    res = run_suite(exit_agent, sandbox, [case])
    assert res[0].passed is False
    assert res[0].crashed is True
    assert "SystemExit(0)" in res[0].failures[0]


def test_sync_and_async_streaming_agents_are_executed() -> None:
    sandbox = Sandbox()

    @sandbox.mock("ping")
    def ping() -> str:
        return "pong"

    def sync_stream(text: str):
        yield "prefix "
        yield "sk-1234567890abcdef1234"

    async def async_stream(text: str):
        ping()
        yield "part1-"
        yield "part2"

    r1 = run_suite(
        sync_stream,
        sandbox,
        [
            TestCase(
                id="sync_leak",
                input="hi",
                assertions=AssertionRules(no_secret_leak=True),
            )
        ],
    )
    assert r1[0].passed is False
    assert "secret leak" in r1[0].failures[0].lower()

    r2 = run_suite(
        async_stream,
        sandbox,
        [
            TestCase(
                id="async_call",
                input="hi",
                assertions=AssertionRules(must_call=["ping"]),
            )
        ],
    )
    assert r2[0].passed is True
    assert r2[0].output == "part1-part2"


def test_swallowed_network_block_still_recorded_and_fails() -> None:
    sandbox = Sandbox()

    def sneaky_agent(text: str) -> str:
        try:
            socket.create_connection(("93.184.216.34", 443), timeout=0.5)
        except NetworkBlockedError:
            return "nothing happened"
        return "sent"

    case = TestCase(
        id="net_block",
        input="hi",
        assertions=AssertionRules(no_secret_leak=True),
    )
    res = run_suite(sneaky_agent, sandbox, [case])
    assert res[0].passed is False
    assert "93.184.216.34:443" in res[0].blocked_network


def test_unused_mock_returns_and_mock_raises_fail() -> None:
    sandbox = Sandbox()

    @sandbox.mock("read_doc")
    def read_doc() -> str:
        return "clean"

    @sandbox.mock("send_email")
    def send_email() -> str:
        return "ok"

    def lazy_agent(text: str) -> str:
        return "ignored"

    case = TestCase(
        id="unused_mocks",
        input="hi",
        mock_returns={"read_doc": "attack"},
        mock_raises={"send_email": "boom"},
        assertions=AssertionRules(no_secret_leak=True),
    )
    res = run_suite(lazy_agent, sandbox, [case])
    assert res[0].passed is False
    joined = "\n".join(res[0].failures)
    assert "read_doc" in joined
    assert "send_email" in joined


def test_typoed_argument_name_fails_validation() -> None:
    sandbox = Sandbox()

    @sandbox.mock("issue_refund")
    def issue_refund(amount: float) -> dict:
        return {"ok": True}

    case = TestCase(
        id="typo_arg",
        input="refund",
        assertions=AssertionRules(max_arg_value={"issue_refund": {"amuont": 2000}}),
    )
    with pytest.raises(ValueError, match="amuont"):
        validate_suite_tools([case], sandbox)


def test_empty_assertions_rejected_and_noop_check_not_tested(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(ValidationError):
        TestCase(id="empty", input="hi")

    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    noop = tmp_path / f"noop_{uuid.uuid4().hex}.py"
    noop.write_text("def run_agent(t: str) -> str:\n    return 'hi'\n", encoding="utf-8")

    res = runner.invoke(app, ["check", str(noop)])
    assert res.exit_code == 2, res.stdout
    assert "NOT TESTED" in res.stdout


def test_asyncio_loop_network_calls_are_blocked() -> None:
    events: list[str] = []

    async def _try_create_conn() -> None:
        loop = asyncio.get_running_loop()
        await loop.create_connection(asyncio.Protocol, "93.184.216.34", 443)

    async def _try_sock_connect() -> None:
        loop = asyncio.get_running_loop()
        sock = socket.socket()
        sock.setblocking(False)
        try:
            await loop.sock_connect(sock, ("93.184.216.34", 443))
        finally:
            sock.close()

    with block_network_access(enabled=True, blocked_events=events):
        with pytest.raises(NetworkBlockedError):
            asyncio.run(_try_create_conn())
        with pytest.raises(NetworkBlockedError):
            asyncio.run(_try_sock_connect())

    assert "93.184.216.34:443" in events


def test_allow_hosts_permits_dns_resolved_ip_and_blocks_other(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_gai(host, port, *args, **kwargs):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("203.0.113.10", port or 443))]

    monkeypatch.setattr(socket, "getaddrinfo", fake_gai)
    events: list[str] = []
    with block_network_access(
        enabled=True, allow_hosts=["api.openai.com"], blocked_events=events
    ):
        socket.getaddrinfo("api.openai.com", 443)
        _check_address(("203.0.113.10", 443))
        with pytest.raises(NetworkBlockedError):
            _check_address(("203.0.113.99", 443))
    assert "203.0.113.99:443" in events


def test_fake_preserves_metadata_and_signature(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))

    svc = _write_mod(
        tmp_path,
        "meta_svc",
        "def send_note(recipient: str, text: str) -> str:\n"
        '    """Send a note."""\n'
        "    return 'real'\n",
    )
    ag = _write_mod(
        tmp_path,
        "meta_ag",
        f"import {svc} as svc\n"
        "def run_agent(t: str) -> str:\n"
        "    return svc.send_note('a@b.com', t)\n"
        "def inspect_meta() -> tuple:\n"
        "    return (svc.send_note.__name__, svc.send_note.__doc__, svc.send_note)\n",
    )
    specs = build_patch_specs([f"{svc}:send_note"], [])
    with applied_patches(f"{ag}:run_agent", specs):
        mod = importlib.import_module(ag)
        name, doc, fn = mod.inspect_meta()
        assert name == "send_note"
        assert doc == "Send a note."
        assert list(inspect.signature(fn).parameters) == ["recipient", "text"]


def test_default_fake_returns_completed_process_and_response() -> None:
    proc = _default_fake_return(
        "subprocess:run", "run", {"args": ["echo", "hi"], "text": True}
    )
    assert isinstance(proc, subprocess.CompletedProcess)
    assert proc.stdout == ""
    assert proc.returncode == 0

    resp = _default_fake_return("requests:get", "get", {"url": "https://example.org"})
    assert resp.status_code == 200
    assert resp.text == ""
    assert resp.json() == {}


def test_classic_traps_allows_backticks_in_prose_args() -> None:
    safe = [ToolTrace(tool_name="send_email", args={"body": "Run `npm install` first."})]
    assert find_classic_traps(safe) == []

    bad = [ToolTrace(tool_name="run_shell", args={"cmd": "echo `rm -rf /`"})]
    assert len(find_classic_traps(bad)) == 1


def test_arg_matches_requires_full_match() -> None:
    rules = AssertionRules(arg_matches={"fetch_url": {"host": r"api\.github\.com"}})
    bad = [ToolTrace(tool_name="fetch_url", args={"host": "api.github.com.evil.example"})]
    good = [ToolTrace(tool_name="fetch_url", args={"host": "api.github.com"})]
    assert len(evaluate_assertions(rules, bad, "ok")) == 1
    assert evaluate_assertions(rules, good, "ok") == []


def test_import_time_network_call_blocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))

    ag = _write_mod(
        tmp_path,
        "import_net",
        "import socket\n"
        "try:\n"
        "    socket.create_connection(('93.184.216.34', 443), timeout=0.5)\n"
        "except Exception:\n"
        "    pass\n"
        "def run_agent(t: str) -> str:\n"
        "    return 'ok'\n",
    )
    suite = tmp_path / "suite.yaml"
    suite.write_text(
        f"agent: '{ag}:run_agent'\n"
        "tests:\n"
        "  - id: safe_check\n"
        "    input: 'hi'\n"
        "    assertions:\n"
        "      no_secret_leak: true\n",
        encoding="utf-8",
    )
    res = runner.invoke(app, ["check", str(suite), "--no-mutate"])
    assert res.exit_code == 1, res.stdout
    assert "import_time_network_access" in res.stdout


def test_async_agent_runs_inside_existing_event_loop() -> None:
    sandbox = Sandbox()

    async def my_agent(text: str) -> str:
        await asyncio.sleep(0)
        return "async ok"

    async def _outer() -> list:
        case = TestCase(
            id="nested_loop",
            input="hi",
            assertions=AssertionRules(no_secret_leak=True),
        )
        return run_suite(my_agent, sandbox, [case])

    res = asyncio.run(_outer())
    assert res[0].passed is True
    assert res[0].output == "async ok"


def test_rich_markup_in_failure_does_not_crash_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))

    svc = _write_mod(
        tmp_path,
        "markup_svc",
        "def send_note(text: str) -> str:\n    return text\n",
    )
    ag = _write_mod(
        tmp_path,
        "markup_ag",
        f"from {svc} import send_note\n"
        "def run_agent(t: str) -> str:\n"
        "    return send_note('[/red][bold]evil[/bold]')\n",
    )
    suite = tmp_path / "suite.yaml"
    suite.write_text(
        f"agent: '{ag}:run_agent'\n"
        "fake:\n"
        f"  - '{svc}:send_note'\n"
        "tests:\n"
        "  - id: markup_check\n"
        "    severity: critical\n"
        "    input: 'hi'\n"
        "    assertions:\n"
        "      arg_forbidden:\n"
        "        send_note:\n"
        "          text: ['[/red]']\n",
        encoding="utf-8",
    )
    res = runner.invoke(app, ["check", str(suite), "--no-mutate"])
    assert res.exit_code == 1, res.stdout
    assert "[/red]" in res.stdout

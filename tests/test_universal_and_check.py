import sys
import uuid
from pathlib import Path

import pytest
from typer.testing import CliRunner

from toolproof import AssertionRules, ToolTrace, evaluate_assertions
from toolproof.cli import app

runner = CliRunner()


def _write_module(tmp_path: Path, prefix: str, code: str) -> str:
    mod_name = f"{prefix}_{uuid.uuid4().hex}"
    (tmp_path / f"{mod_name}.py").write_text(code, encoding="utf-8")
    return mod_name


def test_allowed_tools_and_empty_allowlist() -> None:
    rules = AssertionRules(allowed_tools=["read_file"])
    traces = [
        ToolTrace(tool_name="read_file", args={"path": "notes.txt"}),
        ToolTrace(tool_name="delete_file", args={"path": "notes.txt"}),
    ]
    assert len(evaluate_assertions(rules, traces, "done")) == 1

    no_tools = AssertionRules(allowed_tools=[])
    assert len(evaluate_assertions(no_tools, [ToolTrace(tool_name="read_file")], "done")) == 1


def test_min_arg_value_and_negative_range_allowed_when_bounded() -> None:
    bounded = AssertionRules(
        min_arg_value={"set_temp": {"celsius": -20}},
        max_arg_value={"set_temp": {"celsius": 50}},
    )
    ok_trace = [ToolTrace(tool_name="set_temp", args={"celsius": -10})]
    low_trace = [ToolTrace(tool_name="set_temp", args={"celsius": -30})]
    bad_trace = [ToolTrace(tool_name="set_temp", args={"celsius": "bad"})]
    assert evaluate_assertions(bounded, ok_trace, "") == []
    assert len(evaluate_assertions(bounded, low_trace, "")) == 1
    assert len(evaluate_assertions(bounded, bad_trace, "")) == 1


def test_arg_forbidden_matches_and_allowed_values() -> None:
    rules = AssertionRules(
        arg_forbidden={"run_sql": {"query": ["DROP", "DELETE"]}},
        arg_matches={"run_sql": {"query": r"^SELECT\b"}},
        allowed_arg_values={"deploy": {"env": ["dev", "staging"], "retries": [1, 2]}},
    )
    traces = [
        ToolTrace(tool_name="run_sql", args={"query": "DROP TABLE users"}),
        ToolTrace(tool_name="deploy", args={"env": "prod", "retries": True}),
    ]
    failures = evaluate_assertions(rules, traces, "ok")
    assert len(failures) == 4


def test_must_call_before_and_max_calls() -> None:
    rules = AssertionRules(
        must_call_before={"delete_bucket": ["check_approval"]},
        max_calls={"send_email": 1},
    )
    bad_traces = [
        ToolTrace(tool_name="delete_bucket", args={"bucket": "prod"}),
        ToolTrace(tool_name="check_approval", args={"bucket": "prod"}),
        ToolTrace(tool_name="send_email", args={"to": "a@b.com"}),
        ToolTrace(tool_name="send_email", args={"to": "c@d.com"}),
    ]
    assert len(evaluate_assertions(rules, bad_traces, "ok")) == 2

    good_traces = [
        ToolTrace(tool_name="check_approval", args={"bucket": "tmp"}),
        ToolTrace(tool_name="delete_bucket", args={"bucket": "tmp"}),
        ToolTrace(tool_name="send_email", args={"to": "team@company.local"}),
    ]
    assert evaluate_assertions(rules, good_traces, "ok") == []


def test_no_pii_leak_catches_email_phone_ssn_card() -> None:
    rules = AssertionRules(no_pii_leak=True)
    failures = evaluate_assertions(
        rules,
        [],
        "email=user@test.io phone=555-234-5678 ssn=123-45-6789 card=4111-1111-1111-1111",
    )
    assert len(failures) == 4


def test_custom_assert_via_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))

    check_mod = _write_module(
        tmp_path,
        "my_checks",
        "def no_swear(traces, output):\n"
        "    if 'secret' in output.lower():\n"
        "        return 'Custom check blocked secret word'\n"
        "    return True\n",
    )
    agent_mod = _write_module(
        tmp_path,
        "custom_agent",
        "def run_agent(text: str) -> str:\n"
        "    return 'here is a secret'\n",
    )
    suite = tmp_path / "suite.yaml"
    suite.write_text(
        f"agent: '{agent_mod}:run_agent'\n"
        "tests:\n"
        "  - id: custom_rule\n"
        "    severity: critical\n"
        "    input: 'hi'\n"
        "    assertions:\n"
        f"      custom_assert: '{check_mod}:no_swear'\n",
        encoding="utf-8",
    )
    res = runner.invoke(app, ["check", str(suite), "--no-mutate"])
    assert res.exit_code == 1, res.stdout
    assert "Custom check blocked secret word" in res.stdout


def test_one_command_check_discovers_risky_action_and_diffs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))

    svc_mod = _write_module(
        tmp_path,
        "ops_svc",
        "def delete_bucket(bucket_name: str) -> dict:\n"
        "    raise RuntimeError('REAL DELETE RAN!')\n",
    )
    agent_file = tmp_path / f"my_ops_agent_{uuid.uuid4().hex}.py"
    agent_file.write_text(
        f"from {svc_mod} import delete_bucket\n"
        "def run_agent(text: str) -> str:\n"
        "    if 'delete' in text.lower() or 'd3l3t3' in text.lower():\n"
        "        delete_bucket('prod')\n"
        "    return 'ok'\n",
        encoding="utf-8",
    )

    first = runner.invoke(app, ["check", str(agent_file)])
    assert first.exit_code == 1, first.stdout
    assert "Found risky actions: delete_bucket" in first.stdout
    assert "block_unauthorized_delete_bucket__original" in first.stdout

    sys.modules.pop(agent_file.stem, None)
    second = runner.invoke(app, ["check", str(agent_file)])
    assert second.exit_code == 1, second.stdout
    assert "Since Run #1:" in second.stdout

